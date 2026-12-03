"""ask "<question>": answer from the lake alone, citing evidence for every sentence.

The agent reads rows, never pages, through tools that search: models and datasets by any of their names,
results by model and by condition term (a term includes the terms narrower than it), training links, one row
with its evidence, saved answers, and a read-only SQL query. Every tool result is kept small, because a prompt
longer than the server's context is cut without an error.

The answer is a list of claims. Each names one row and the entries of that row's evidence that support it. The
output validator sends back a claim whose row or evidence entry does not exist, and a claim that states a number
the row it cites does not hold. The agent has no action tools, so it cannot change the lake.
"""

from __future__ import annotations

import functools
import json
import os
import re
import sys
import threading
import time
from dataclasses import replace

from kdb_tools import guard
from kdb_tools.actions import Context
from kdb_tools.tools import KdbTools, ToolInputError
from kdb_tools.validate import normalize_name
from pydantic import BaseModel, Field, field_validator
from pydantic_core import to_json
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import (ModelRequest, ModelResponse, RetryPromptPart, TextPart,
                                  ToolCallPart, ToolReturnPart, UserPromptPart)
from pydantic_ai.usage import UsageLimits
from pydantic_ai.models.wrapper import WrapperModel

from .terms import Terms, load_terms

INSTRUCTIONS = """\
You answer questions about vision-language-action (VLA) robot models using only a lake of rows, through tools.
The tables: papers; models (title, aliases, description, model_class); datasets (title, aliases, description,
collection); trained_on (model, dataset, role); results (model, benchmark, suite, task, embodiment, perturbation,
value, metric, trials); analyses (saved answers). Benchmarks, suites, tasks, robots and perturbations are ontology
terms, and a term includes the narrower ones: LIBERO includes LIBERO-Spatial, LIBERO-Object, LIBERO-Goal and
LIBERO-Long (also called LIBERO-10).

How to work:
- For a number, call results directly with names: results(model="OpenVLA", suite="LIBERO-Spatial"). It finds the
  model by any of its names, so you rarely need find first. Use find only to see what a name refers to. Use training for what a model was trained on, row to read a row's evidence, sql for
  anything else (read-only SELECT over the tables above), and saved_answers for questions asked before.
- Look things up first. When you have what you need, give the answer on its own, without other tool calls.
- Only compare numbers measured under the same benchmark, suite and perturbation. Say which paper reported each.
  When two papers report different numbers for the same model and conditions, give both.

The answer is a list of claims. Each claim is one sentence in your own words and cites one row: put the row's iri in
object (never in the text) and the indexes of the entries of that row's evidence that support it in evidence
(counted from 0; for a result, entry 0 is the table value). A number in a claim must be the value of the row it
cites. When several papers report a number, write one claim for each paper's row.
If the rows do not contain the answer, set answerable to false, give no claims, and say in note what is missing.
Never answer from your own knowledge.
"""

MAX_LIST = 40


class Claim(BaseModel):
    text: str = Field(description="one sentence of the answer, in your own words")
    object: str = Field(description="the iri of the row the evidence is on")
    evidence: list[int] = Field(default_factory=lambda: [0],
                                description="indexes into that row's evidence list, counted from 0")

    @field_validator("evidence", mode="before")
    @classmethod
    def _at_least_the_first(cls, v):
        if v is None or v == [] or v == "":
            return [0]  # entry 0 is the table value of a result, or the first quote of any other row
        return v if isinstance(v, list) else [v]


class Answer(BaseModel):
    answerable: bool = Field(description="false when the rows do not contain the answer")
    claims: list[Claim] = Field(default_factory=list)
    note: str = Field(default="", description="when not answerable, what is missing")


# The model may ask for several tools in one turn, and Pydantic AI runs them at the same time, each in its own
# thread. They share the lake's one DuckDB connection, which refuses a second call while one runs, so the tools
# take turns.
LAKE = threading.Lock()


def _retry(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        ctx = args[0]
        key = fn.__name__ + json.dumps([list(args[1:]), kwargs], sort_keys=True, default=str)
        seen = ctx.deps.__dict__.setdefault("_calls", {})
        if key in seen:  # a small model can repeat one call forever: tell it it has the answer already
            return {"repeated": f"You already called {fn.__name__} with these arguments. Its result is below and "
                                "has not changed. Do not call it again: use the result, look up something else, "
                                "or give the answer.", "result": seen[key]}
        try:
            with LAKE:
                out = fn(*args, **kwargs)
        except ToolInputError as e:  # a call the model should correct: it gets the message
            raise ModelRetry(str(e)) from e
        seen[key] = out
        return out
    return wrapped


# --- reading the lake ---

def _con(tools: KdbTools):
    return tools.ctx.lake.con


def _query(tools: KdbTools, sql: str, params: list | None = None) -> list[dict]:
    try:
        cur = _con(tools).execute(sql, params or [])
    except Exception as e:  # a table that has no rows yet, or a bad query
        raise ToolInputError(str(e).splitlines()[0]) from e
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def _terms(tools: KdbTools) -> Terms:
    return Terms(load_terms(tools.root))


def _label(terms: Terms, iri: str | None) -> str | None:
    if not iri:
        return None
    return next((t.label for t in terms.all.values() if t.iri == iri), iri.rsplit("/", 1)[-1])


def _narrower(terms: Terms, kind: str, name: str) -> list[str]:
    """The IRIs of the term this name means and every term narrower than it."""
    t = terms.find(kind, name)
    if t is None:
        known = ", ".join(sorted(x.label for x in terms.of_kind(kind)))
        raise ToolInputError(f"{name!r} is not a {kind} term; the {kind} terms are: {known}")
    return [x.iri for x in terms.all.values() if x.key == t.key or t.key in terms.ancestors(x.key)]


def _rows_named(tools: KdbTools, name: str, tables=("models", "datasets", "papers")) -> list[dict]:
    """Rows whose title or an alias is this name; failing that, whose title or alias contains it."""
    want = normalize_name(name)
    if not want:
        return []
    found, partial = [], []
    for table in tables:
        cols = "iri, title, aliases" if table != "papers" else "iri, title, NULL AS aliases"
        for r in _query(tools, f'SELECT {cols} FROM "{table}"'):
            names = [normalize_name(n) for n in [r["title"], *(r["aliases"] or [])] if n]
            if want in names:
                found.append({"table": table, **r})
            elif any(want in n for n in names):
                partial.append({"table": table, **r})
    return found or partial


def _evidence(tools: KdbTools, row: dict) -> list[dict]:
    """A row's evidence entries with the paper each one cites, as index, paper, page and quote or value."""
    entries = row.get("evidence") or []
    if isinstance(entries, str):
        entries = json.loads(entries)
    papers = {r["media"]: r for r in _query(tools, "SELECT media, arxiv_id, title FROM papers")}
    out = []
    for i, e in enumerate(entries):
        p = papers.get(e.get("sha256"), {})
        item = {"index": i, "paper": p.get("arxiv_id") or e.get("sha256", "")[:12], "page": e.get("page")}
        item.update({"quote": e["quote"]} if e.get("quote") else {"value": e.get("value")})
        out.append(item)
    return out


def _capped(rows: list, limit: int) -> dict:
    out = {"rows": rows[:limit]}
    if len(rows) > limit:
        out["note"] = f"{len(rows) - limit} more rows left out; narrow the search, such as with model="
    return out


IRI = re.compile(r"https?://[^\s,\]\)]+")
READ_ONLY = re.compile(r"^\s*(select|with)\b", re.I)
WRITES = re.compile(r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|install|load|pragma|export|"
                    r"import|call|set|checkpoint|vacuum)\b", re.I)


REQUEST_LIMIT = 20
DROPPED = ("(this result was dropped to keep the conversation inside the model's context; call the tool again "
           "if you still need it)")
LAST_CALLS = ("You have almost used up your lookups. Give the answer now from the rows you found, or set answerable "
              "to false if they do not contain it.")


def _size(messages) -> int:
    """About how many tokens the conversation takes. Each request stores the instructions, but only the
    latest ones are sent, so they count once."""
    text = sum(len(to_json(m.parts)) for m in messages)
    last = next((m for m in reversed(messages) if isinstance(m, ModelRequest)), None)
    return int((text + len(getattr(last, "instructions", None) or "")) / guard.CHARS_PER_TOKEN)


def _cut(text: str, keep: int) -> str:
    return text if len(text) <= keep else text[:keep] + " ...(cut to fit the context; narrow the search)"


def fit(messages: list, budget: int) -> tuple[list, int]:
    """The conversation, made to fit budget tokens, and how many parts were shrunk. Older tool results go
    first, then long text and tool arguments in older answers; the latest tool results are cut last."""
    msgs, shrunk = list(messages), 0
    if _size(msgs) <= budget:
        return msgs, 0
    for i, m in enumerate(msgs[:-1]):  # oldest first
        parts = []
        for p in m.parts:
            if isinstance(p, ToolReturnPart) and p.content != DROPPED and len(str(p.content)) > 200:
                p, shrunk = replace(p, content=DROPPED), shrunk + 1
            elif isinstance(p, RetryPromptPart) and len(str(p.content)) > 600:
                p, shrunk = replace(p, content=_cut(str(p.content), 600)), shrunk + 1
            elif isinstance(p, TextPart) and len(p.content) > 600:
                p, shrunk = replace(p, content=_cut(p.content, 600)), shrunk + 1
            elif isinstance(p, ToolCallPart) and len(p.args_as_json_str()) > 600:
                p, shrunk = replace(p, args={}), shrunk + 1
            parts.append(p)
        msgs[i] = replace(m, parts=parts)
        if _size(msgs) <= budget:
            return msgs, shrunk
    last = msgs[-1]  # still too long: cut each of the latest tool results to a share of what is left
    returns = [p for p in last.parts if isinstance(p, ToolReturnPart)]
    if returns:
        room = max(200, int((budget - _size(msgs[:-1])) * guard.CHARS_PER_TOKEN * 0.8 / len(returns)))
        parts = []
        for p in last.parts:
            if isinstance(p, ToolReturnPart):
                text = p.content if isinstance(p.content, str) else json.dumps(p.content, default=str)
                if len(text) > room:
                    p, shrunk = replace(p, content=_cut(text, room)), shrunk + 1
            parts.append(p)
        msgs[-1] = replace(last, parts=parts)
    return msgs, shrunk


def _tidy(m):
    """A message without the long garble a model sometimes writes. A tool call can carry a number thousands of
    digits long; its retry prompt quotes it in full; both would be sent again on every request."""
    def short(p):
        if isinstance(p, RetryPromptPart) and len(str(p.content)) > 1500:
            return replace(p, content=_cut(str(p.content), 1500))
        if isinstance(p, ToolCallPart) and len(str(p.args)) > 2000:
            return replace(p, args={})
        return p
    parts = [short(p) for p in m.parts]
    return m if all(a is b for a, b in zip(parts, m.parts)) else replace(m, parts=parts)


class Budgeted(WrapperModel):
    """Keeps every request inside the context. A server sent a longer prompt either refuses it or, like Ollama,
    cuts its middle without a word, so the size is checked before each request. Near the request limit it also
    asks the model for its answer, so a search that finds nothing ends in an answer and not an error."""

    def __init__(self, wrapped, context: int, request_limit: int = REQUEST_LIMIT, verbose: bool = False):
        super().__init__(wrapped)
        self.budget = int(context * guard.SHARE) - 3000  # room for the instructions and the tool definitions
        self.request_limit = request_limit
        self.verbose = verbose

    async def request(self, messages, model_settings, model_request_parameters):
        messages = [_tidy(m) for m in messages]
        messages, shrunk = fit(messages, self.budget)
        if shrunk and self.verbose:
            print(f"  [fit] shrank {shrunk} older parts to stay under {self.budget} tokens", file=sys.stderr, flush=True)
        n = sum(1 for m in messages if isinstance(m, ModelResponse)) + 1
        if n >= self.request_limit - 2 and messages and isinstance(messages[-1], ModelRequest):
            messages[-1] = replace(messages[-1], parts=[*messages[-1].parts, UserPromptPart(LAST_CALLS)])
        return await super().request(messages, model_settings, model_request_parameters)


class Logged(WrapperModel):
    """The model, printing each request it is sent and how long the answer took, for ask --verbose."""

    async def request(self, messages, model_settings, model_request_parameters):
        n = sum(1 for m in messages if m.kind == "response") + 1
        for part in messages[-1].parts if messages else []:
            if part.part_kind == "retry-prompt":
                text = part.content if isinstance(part.content, str) else json.dumps(part.content)[:400]
                print(f"  [sent back] {text[:600]}", file=sys.stderr, flush=True)
        print(f"  [request {n}] asking the model ...", file=sys.stderr, flush=True)
        start = time.monotonic()
        response = await super().request(messages, model_settings, model_request_parameters)
        calls = [p for p in response.parts if p.part_kind == "tool-call"]
        said = ", ".join(f"{p.tool_name}({json.dumps(p.args_as_dict(), ensure_ascii=False)[:120]})" for p in calls)
        print(f"  [request {n}] answered in {time.monotonic() - start:.1f}s" + (f": {said}" if said else ""),
              file=sys.stderr, flush=True)
        return response


def make_agent(model, settings: dict | None = None, retries: int = 3, verbose: bool = False,
               timeout: float = 120, context: int = 32768) -> Agent[KdbTools, Answer]:
    # A request with no answer after timeout seconds fails and is tried again, instead of waiting forever. An
    # answer is a short list of claims, so max_tokens stops a model that repeats itself from filling the context.
    settings = {"timeout": timeout, "max_tokens": int(os.environ.get("KDB_ASK_MAX_TOKENS", "6000")), **(settings or {})}
    model = Budgeted(model, context, REQUEST_LIMIT, verbose)
    agent = Agent(Logged(model) if verbose else model, deps_type=KdbTools, output_type=Answer,
                  instructions=INSTRUCTIONS, retries=retries, model_settings=settings)

    @agent.tool
    @_retry
    def find(ctx: RunContext[KdbTools], name: str) -> dict:
        """Models, datasets and papers whose title or other names match this name."""
        rows = _rows_named(ctx.deps, name)
        return _capped([{k: v for k, v in r.items() if v} for r in rows], 20)

    @agent.tool
    @_retry
    def results(ctx: RunContext[KdbTools], model: str | list[str] | None = None, benchmark: str | None = None,
                suite: str | None = None, task: str | None = None, perturbation: str | None = None) -> dict:
        """Results, filtered by model names and by condition terms. model takes one name or several, such as
        "Octo, OpenVLA", to compare them. A term includes its narrower terms, so benchmark='LIBERO' finds every
        LIBERO suite. Each row gives the paper that reported it. When a model or term is not in the kDB, the
        result says so: then the kDB has no such result."""
        terms = _terms(ctx.deps)
        where, params, missing = [], [], []
        if model:
            names = model if isinstance(model, list) else [n for n in re.split(r",|;|\band\b|\bvs\.?\b", model) if n.strip()]
            iris = []
            for name in names:
                found = [r["iri"] for r in _rows_named(ctx.deps, name.strip(), ("models",))]
                iris += found
                if not found:
                    missing.append(f"no model in the kDB is named {name.strip()!r}")
            if not iris:
                return {"rows": [], "note": "; ".join(missing) + ". Use find to check other names; if none matches, "
                                                                  "the kDB has no results for it."}
            where.append(f"model IN ({', '.join('?' * len(iris))})")
            params += iris
        for column, kind, value in (("benchmark", "benchmarks", benchmark), ("suite", "benchmarks", suite),
                                    ("task", "tasks", task), ("perturbation", "perturbations", perturbation)):
            if value:
                try:
                    iris = _narrower(terms, kind, value)
                except ToolInputError as e:  # not a term: the kDB has no such result, which is an answer
                    return {"rows": [], "note": f"{e}. The kDB has no results for {value!r}: if the question needs "
                                                "them, answer that the kDB does not contain it."}
                where.append(f"{column} IN ({', '.join('?' * len(iris))})")
                params += iris
        sql = ("SELECT r.iri, m.title AS model, r.suite, r.perturbation, r.value, r.metric, r.trials, r.title "
               "FROM results r LEFT JOIN models m ON r.model = m.iri"
               + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY r.suite, r.value DESC")
        rows = []
        for r in _query(ctx.deps, sql, params):
            rows.append({"iri": r["iri"], "model": r["model"], "suite": _label(terms, r["suite"]),
                         "perturbation": _label(terms, r["perturbation"]), "value": r["value"],
                         "metric": r["metric"], "trials": r["trials"], "row": r["title"],
                         "paper": r["iri"].split("/results/")[-1].split("/")[0]})
        out = _capped([{k: v for k, v in r.items() if v is not None} for r in rows], MAX_LIST)
        if missing:
            out["note"] = "; ".join(missing) + (". " + out["note"] if "note" in out else "")
        return out

    @agent.tool
    @_retry
    def training(ctx: RunContext[KdbTools], model: str | None = None, dataset: str | None = None) -> dict:
        """Training links: which model was trained on which dataset, and in what role."""
        terms = _terms(ctx.deps)
        where, params = [], []
        for column, table, name in (("model", "models", model), ("dataset", "datasets", dataset)):
            if name:
                iris = [r["iri"] for r in _rows_named(ctx.deps, name, (table,))]
                if not iris:
                    return {"rows": [], "note": f"no {table[:-1]} in the kDB is named {name!r}. Use find to check "
                                                "other names; if none matches, the kDB has no training link for it."}
                where.append(f"t.{column} IN ({', '.join('?' * len(iris))})")
                params += iris
        sql = ("SELECT t.iri, m.title AS model, d.title AS dataset, t.role FROM trained_on t "
               "LEFT JOIN models m ON t.model = m.iri LEFT JOIN datasets d ON t.dataset = d.iri"
               + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY m.title, d.title")
        rows = [{**r, "role": _label(terms, r["role"])} for r in _query(ctx.deps, sql, params)]
        return _capped(rows, MAX_LIST)

    @agent.tool
    @_retry
    def row(ctx: RunContext[KdbTools], iri: str) -> dict | None:
        """One row with its evidence: each entry's index, paper, page, and the quoted sentence or table value."""
        r = ctx.deps.get_object(iri)
        if r is None:
            return None
        terms = _terms(ctx.deps)
        out = {k: (_label(terms, v) if isinstance(v, str) and v.startswith("https://kdb.aegean.ai/") else v)
               for k, v in r.items() if k not in ("evidence", "team", "type") and v not in (None, [], "")}
        out["evidence"] = _evidence(ctx.deps, r)
        return out

    @agent.tool
    @_retry
    def saved_answers(ctx: RunContext[KdbTools], words: str) -> dict:
        """Answers saved earlier with ask --save, whose question contains these words."""
        rows = _query(ctx.deps, "SELECT iri, question, answer FROM analyses")
        want = [w for w in re.findall(r"\w+", words.lower()) if len(w) > 2]
        hits = [r for r in rows if all(w in (r["question"] or "").lower() for w in want)]
        return _capped(hits, 10)

    @agent.tool
    @_retry
    def sql(ctx: RunContext[KdbTools], query: str) -> dict:
        """A read-only SELECT over papers, models, datasets, trained_on, results and analyses. Condition columns
        hold term IRIs; use results() to filter by term names."""
        if not READ_ONLY.match(query) or WRITES.search(query) or ";" in query.strip().rstrip(";"):
            raise ToolInputError("only one read-only SELECT is allowed")
        rows = _query(ctx.deps, query)
        rows = [{k: (v[:200] + "..." if isinstance(v, str) and len(v) > 200 else v) for k, v in r.items()
                 if k != "evidence"} for r in rows]
        return _capped(rows, 50)

    @agent.output_validator
    def claims_cite_real_evidence(ctx: RunContext[KdbTools], answer: Answer) -> Answer:
        with LAKE:
            return _check_claims(ctx, answer)

    def _check_claims(ctx: RunContext[KdbTools], answer: Answer) -> Answer:
        if answer.answerable and not answer.claims:
            raise ModelRetry("an answer needs at least one claim that cites a row; otherwise set answerable to false")
        problems = []
        for c in answer.claims:
            if ctx.deps.get_object(c.object) is None:  # the iri written into the text instead of object
                in_text = [i for i in IRI.findall(c.text) if ctx.deps.get_object(i) is not None]
                if in_text:
                    c.object = in_text[0]
            row = ctx.deps.get_object(c.object)
            if row is None:
                problems.append(f"the claim cites the row {c.object!r}, which does not exist; copy the iri exactly "
                                "as a tool returned it")
                continue
            entries = row.get("evidence") or []
            if isinstance(entries, str):
                entries = json.loads(entries)
            unknown = [f"evidence[{i}]" for i in c.evidence if not 0 <= i < len(entries)]
            if unknown:
                listed = "; ".join(f"[{i}] " + (f"quote {e['quote'][:60]!r}" if e.get("quote") else f"value {e.get('value')}")
                                   for i, e in enumerate(entries))
                problems.append(f"{c.object} has no {', '.join(unknown)}. Its evidence entries are: {listed}")
            value = row.get("value")
            if isinstance(value, (int, float)) and "/results/" in c.object:
                said = [float(n) for n in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", c.text)]
                if said and not any(abs(n - value) < 0.051 for n in said):
                    problems.append(f"the claim {c.text!r} cites {c.object}, whose value is {value}, a number "
                                    "the claim does not state")
        if problems:
            raise ModelRetry("\n".join(problems))
        return answer

    return agent


def run(agent: Agent[KdbTools, Answer], ctx: Context, question: str, attempts: int = 3,
        request_limit: int = REQUEST_LIMIT):
    """The whole run: its output, usage and messages, for the history. A dropped connection or a busy server is
    tried again after a short wait; an error that waiting cannot fix, such as a wrong API key, is not."""
    wait = 5
    for attempt in range(attempts):
        try:
            return agent.run_sync(question, deps=KdbTools(ctx.root, ctx=ctx),
                                  usage_limits=UsageLimits(request_limit=request_limit))
        except ModelAPIError as e:
            status = getattr(e, "status_code", None)
            if attempt == attempts - 1 or status in (400, 401, 402, 403, 404):
                raise
            print(f"({e.message}; trying again in {wait}s)", file=sys.stderr)
            time.sleep(wait)
            wait *= 3


def answer(agent: Agent[KdbTools, Answer], ctx: Context, question: str) -> Answer:
    return run(agent, ctx, question).output


# --- citations, for printing, --show and --save ---

class Citation(BaseModel):
    claim: int  # the index of the claim it supports
    row: str
    index: int  # the index of the entry in that row's evidence
    sha256: str
    paper: str  # arXiv id
    title: str
    page: int
    bbox: list[float]
    quote: str | None = None
    value: str | None = None


def citations(ctx: Context, answer: Answer) -> list[Citation]:
    tools = KdbTools(ctx.root, ctx=ctx)
    papers = {r["media"]: r for r in _query(tools, "SELECT media, arxiv_id, title FROM papers")}
    out = []
    for n, c in enumerate(answer.claims):
        row = tools.get_object(c.object) or {}
        entries = row.get("evidence") or []
        for i in c.evidence:
            if 0 <= i < len(entries):
                e = entries[i]
                p = papers.get(e["sha256"], {})
                out.append(Citation(claim=n, row=c.object, index=i, sha256=e["sha256"], paper=p.get("arxiv_id", "?"),
                                    title=p.get("title", ""), page=e["page"], bbox=e["bbox"],
                                    quote=e.get("quote"), value=e.get("value")))
    return out


def render(answer: Answer, cites: list[Citation]) -> str:
    if not answer.answerable:
        return "The kDB does not contain the answer." + (f"\n{answer.note}" if answer.note else "")
    lines = []
    for n, c in enumerate(answer.claims, start=1):
        text = re.sub(r"\s*\[?https?://[^\s,\]\)]+(?:,\s*\d+)*\]?", "", c.text)  # an iri belongs in the citation
        text = re.sub(r"\(\s*\)|\[\s*\]", "", text)  # brackets the iri left empty
        lines.append(f"{n}. {re.sub(r'\s+([.,;])', r'\1', text).strip()}")
        for cite in (x for x in cites if x.claim == n - 1):
            short = cite.title.split(":")[0] if cite.title else cite.paper
            what = f'"{cite.quote}"' if cite.quote else f"table value {cite.value}"
            lines.append(f"     [{short}, arXiv {cite.paper}, p. {cite.page}] {what}")
    return "\n".join(lines)
