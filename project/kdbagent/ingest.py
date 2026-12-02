"""ingest <pdf>: read one paper and add what it says to the lake.

1. Register the PDF with RegisterMedia, so every row can cite it by its sha256.
2. Read it a few pages at a time. Each page is given to the model column by column (layout.py), with
   every table number tagged by an id. The model returns typed facts: models and datasets with a
   quote, training links with a quote, and results that cite a table number by its id. The output
   validator looks up every quote on its page and every id, and sends back what is wrong once;
   after that it drops what is still wrong rather than writing it.
3. write_rows (code, not the model) merges the facts with the rows already in the lake, highlights
   every quote and value in annotated/<arxiv-id>.pdf, registers that copy, and writes the rows with
   UpsertObjects. A row this paper does not affect is not written.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pdfplumber
from kdb_tools import guard
from kdb_tools.actions import Context, Failed
from kdb_tools.actions.objects import DeleteObjects, RegisterMedia, UpsertObjects
from kdb_tools.annotate import highlight
from kdb_tools.locate import find_quote
from kdb_tools.media import sha256_of
from kdb_tools.tools import Checked, KdbTools
from kdb_tools.validate import normalize_name
from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior

from .layout import Cell, has_references_heading, looks_like_references, render_page
from .terms import Terms, load_terms

CLASSES = "https://kdb.aegean.ai/vla/classes/"
VLA_TERM = "robotics/models/vision-language-action-model"

# The arXiv version of each library paper, as the project page links it.
VERSIONS = {
    "2112.03227": "v4", "2212.06817": "v2", "2304.13705": "v1", "2308.12952": "v3", "2303.04137": "v5",
    "2306.03310": "v2", "2310.08864": "v9", "2307.15818": "v1", "2411.19650": "v1", "2403.12945": "v2",
    "2405.12213": "v2", "2406.09246": "v3", "2410.07864": "v2", "2412.14058": "v4", "2405.05941": "v1",
    "2409.12514": "v5", "2412.10345": "v3", "2410.24164": "v4", "2503.22020": "v1", "2503.19757": "v2",
    "2501.09747": "v1", "2503.14734": "v2", "2504.19854": "v1", "2502.19645": "v2", "2505.19789": "v4",
    "2509.09674": "v1", "2506.01844": "v1", "2501.15830": "v5", "2505.06111": "v3", "2504.16054": "v1",
}

# The full title of each library paper, as the project page lists it. A paper row always takes this title, so a
# model that misreads page 1 cannot give a paper a wrong or shared name.
TITLES = {
    "2112.03227": "CALVIN: A Benchmark for Language-Conditioned Policy Learning for Long-Horizon Robot Manipulation Tasks",
    "2212.06817": "RT-1: Robotics Transformer for Real-World Control at Scale",
    "2304.13705": "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware",
    "2308.12952": "BridgeData V2: A Dataset for Robot Learning at Scale",
    "2303.04137": "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion",
    "2306.03310": "LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning",
    "2310.08864": "Open X-Embodiment: Robotic Learning Datasets and RT-X Models",
    "2307.15818": "RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control",
    "2411.19650": "CogACT: A Foundational Vision-Language-Action Model for Synergizing Cognition and Action in "
                  "Robotic Manipulation",
    "2403.12945": "DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset",
    "2405.12213": "Octo: An Open-Source Generalist Robot Policy",
    "2406.09246": "OpenVLA: An Open-Source Vision-Language-Action Model",
    "2410.07864": "RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation",
    "2412.14058": "What Matters in Building Vision-Language-Action Models for Generalist Robots",
    "2405.05941": "Evaluating Real-World Robot Manipulation Policies in Simulation",
    "2409.12514": "TinyVLA: Toward Fast, Data-Efficient Vision-Language-Action Models for Robotic Manipulation",
    "2412.10345": "TraceVLA: Visual Trace Prompting Enhances Spatial-Temporal Awareness for Generalist Robotic "
                  "Policies",
    "2410.24164": "π0: A Vision-Language-Action Flow Model for General Robot Control",
    "2503.22020": "CoT-VLA: Visual Chain-of-Thought Reasoning for Vision-Language-Action Models",
    "2503.19757": "Dita: Scaling Diffusion Transformer for Generalist Vision-Language-Action Policy",
    "2501.09747": "FAST: Efficient Action Tokenization for Vision-Language-Action Models",
    "2503.14734": "GR00T N1: An Open Foundation Model for Generalist Humanoid Robots",
    "2504.19854": "NORA: A Small Open-Sourced Generalist Vision Language Action Model for Embodied Tasks",
    "2502.19645": "Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success",
    "2505.19789": "What Can RL Bring to VLA Generalization? An Empirical Study",
    "2509.09674": "SimpleVLA-RL: Scaling VLA Training via Reinforcement Learning",
    "2506.01844": "SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics",
    "2501.15830": "SpatialVLA: Exploring Spatial Representations for Visual-Language-Action Model",
    "2505.06111": "UniVLA: Learning to Act Anywhere with Task-centric Latent Actions",
    "2504.16054": "π0.5: a Vision-Language-Action Model with Open-World Generalization",
    "2510.13626": "LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models",
}

# Names a paper gives its own method, which must be resolved to the model it presents.
SELF_NAMES = {"ours", "ourmethod", "ourmodel", "ourapproach", "thiswork", "ourbestmodel", "ourpolicy"}
GENERIC = SELF_NAMES | {"baseline", "model", "policy", "themodel", "vla", "vlas", "dataset", "data"}


# --- what the model returns ---

class Entity(BaseModel):
    name: str = Field(description="the model or dataset, named as the paper names it")
    kind: Literal["model", "dataset"]
    aliases: list[str] = Field(default_factory=list, description="other names the paper uses for it; often empty")
    description: str = Field(description="one short sentence in your own words, supported by the quote")
    quote: str = Field(description="one sentence copied word for word from the page")
    page: int
    is_vla: bool = Field(default=False, description="models only: true if it is a vision-language-action model")
    collection: list[str] = Field(default_factory=list,
                                  description="datasets only: how the data was collected, as collection terms")


class Training(BaseModel):
    model: str
    dataset: str
    role: str = Field(description="a training role term, such as pretraining or fine-tuning")
    quote: str = Field(description="the sentence that says the model was trained on the dataset, word for word")
    page: int


class Result(BaseModel):
    model: str = Field(description="the model in the table row; for 'Ours', the model this paper presents")
    setting: str = Field(default="", description="what tells this row apart from others of the same model, or empty")
    page: int
    cell: str = Field(description="the id of the number, such as v12")
    value: str = Field(description="the number at that id, as printed, such as 84.7")
    benchmark: str
    suite: str = Field(description="the suite term; the benchmark itself when it has no suites")
    task: str = Field(default="", description="a task term, or empty")
    embodiment: str = Field(default="", description="a robot term, or empty")
    perturbation: str = Field(default="", description="a perturbation term, or empty")
    metric: str = Field(default="success rate (%)")
    trials: int | None = Field(default=None, description="trials per number, only if a sentence states it")
    trials_quote: str = Field(default="", description="that sentence, word for word, or empty")
    trials_page: int | None = None


class ChunkFacts(BaseModel):
    paper_title: str = Field(default="", description="the paper's full title, only when page 1 is in this chunk")
    presented_models: list[str] = Field(default_factory=list,
                                        description="the model or models this paper itself introduces")
    entities: list[Entity] = Field(default_factory=list)
    training: list[Training] = Field(default_factory=list)
    results: list[Result] = Field(default_factory=list)


INSTRUCTIONS = """\
You read pages of a research paper about vision-language-action (VLA) robot models and return facts as JSON.

The text of each page starts with '=== page N ==='. Lines are in reading order, column by column, and '|' separates
the cells of a table row. In table rows, every number is followed by an id such as [v12]. Cite a table number by
that id and its page. Never copy the [v..] ids into a quote.

Return:
- paper_title: the full title, only when page 1 is among these pages.
- presented_models: the name of the model this paper introduces, if any.
- entities: robot models and datasets these pages describe. For each one: its name as the paper writes it, any other
  names the paper uses for it (aliases), a description in your own words, and a quote: one whole sentence copied
  word for word from one page that supports the description. For a model, is_vla is true when it is a
  vision-language-action model. For a dataset, collection lists how its data was collected, using the collection
  terms below.
- training: every sentence that says a model was trained, pretrained or fine-tuned on a dataset, with the role
  term below that fits best.
- results: the numbers in result tables whose caption or header names the benchmark LIBERO, CALVIN or SIMPLER (or
  LIBERO-Plus, only in a paper that names it). Real-robot experiments are not benchmarks: a physical WidowX, Franka
  or Google robot, tasks such as 'put carrot in bowl', 'real-world', 'BridgeData' or 'Franka-Tabletop' evaluations.
  Skip them, even when that means skipping a whole table. One entry per number: the model
  of that row, the cell id and page, and the benchmark, suite, task, robot and perturbation as terms from the lists
  below. If the row says Ours or our method, use the name of the model this paper presents. Use setting to say what
  tells the row apart from other rows of the same model, such as 'wrist camera and proprioception'. Skip averages
  (rows or columns named Avg, Average, Mean or Total), ranks, numbers of parameters, numbers in figures (axis ticks,
  bar labels, heatmaps) and anything that is not a result. Drops and gains (after ↓, ↑ or Δ) have no id: skip them.
  A table may give a model's name on a line of its own, followed by one row per suite: those rows are that model's.
  A table may continue from the end of the previous page, shown before the pages for context. A column of results
  under a perturbation (Camera, Robot, Language, Light, Background, Noise, Layout) names that perturbation term; an
  'Original' or unperturbed column has no perturbation. A table of two perturbations at once (pairwise) has no single
  perturbation term: skip it. If a sentence on these pages says how many
  trials or episodes each number is averaged over, give trials, trials_quote (copied word for word) and trials_page.
  A LIBERO number always needs its suite: libero-spatial, libero-object, libero-goal, libero-long (also called
  LIBERO-10) or libero-90. The column or row header names it. For CALVIN and SIMPLER, the suite is the benchmark.

Rules: copy quotes exactly, from one column, one sentence each. Use only term names from the lists below. Do not
guess: leave out anything the pages do not state. Return empty lists when these pages hold nothing to extract.
"""


@dataclass
class Paper:
    """The paper being ingested, as the lake knows it."""

    pdf: Path
    sha256: str  # its key in kdb.media; every MediaRef that cites the paper names it

    @property
    def arxiv_id(self) -> str:
        return self.pdf.stem  # the library keeps each paper as papers/<arxiv-id>.pdf


@dataclass
class Read:
    """What the model returned for the whole paper, with the table numbers it can cite."""

    title: str = ""
    presented: list[str] = field(default_factory=list)
    entities: list[Entity] = field(default_factory=list)
    training: list[Training] = field(default_factory=list)
    results: list[Result] = field(default_factory=list)
    cells: dict[str, Cell] = field(default_factory=dict)

    @property
    def facts(self) -> list:
        return [*self.entities, *self.training, *self.results]


@dataclass
class Ingested:
    paper: Paper
    facts: list
    rows: list[str]  # what write_rows wrote, each as <table>/<iri>
    checked: Checked = field(default_factory=Checked)  # okf-validate and okf-ground on those rows only
    dropped: list[str] = field(default_factory=list)  # facts left out, with the reason


class ServerRefused(RuntimeError):
    """The server will not answer at all, such as for a wrong API key: stop rather than skip every page."""


class DailyLimit(RuntimeError):
    """The key has used up its requests for the day: no page can be read until the limit resets."""


class TooLong(RuntimeError):
    """The model's answer ran past max_tokens: read fewer pages at a time."""


class NothingRead(RuntimeError):
    """No page of the paper could be read, so nothing is written."""


@dataclass
class ChunkDeps:
    pdf: Path
    pages: list[int]
    cells: dict[str, Cell]
    terms: Terms | None = None


# --- the agent ---

def _problems(deps: ChunkDeps, out: ChunkFacts) -> list[str]:
    problems = []
    with pdfplumber.open(deps.pdf) as doc:
        texts: dict[int, str] = {}

        def squashed(page: int) -> str:
            if page not in texts:
                texts[page] = doc.pages[page - 1].extract_text() or ""
            return texts[page]

        def check(page: int, quote: str, what: str):
            if page not in deps.pages:
                problems.append(f"{what}: page {page} is not one of the pages you were given ({deps.pages})")
            elif "[v" in quote:
                problems.append(f"{what}: remove the [v..] ids from the quote {quote!r}")
            elif not find_quote(doc.pages[page - 1], quote):
                problems.append(f"{what}: {quote!r} is not on page {page} word for word")
        for e in out.entities:
            check(e.page, e.quote, f"entity {e.name}")
        for t in out.training:
            check(t.page, t.quote, f"training {t.model} on {t.dataset}")
        for r in out.results:
            cell = deps.cells.get(f"{r.page}:{r.cell}")
            if cell is None:
                problems.append(f"result {r.model}: there is no number {r.cell} on page {r.page}")
            elif number(r.value) != number(cell.text):
                problems.append(f"result {r.model}: {r.cell} on page {r.page} holds {cell.text}, not {r.value}; "
                                "give the id that follows the number you mean")
            elif deps.terms is not None:
                row = _result_row(r, cell, deps.terms, squashed(r.page))
                if isinstance(row, str):
                    problems.append(f"result {r.model} {r.cell} on page {r.page}: {row}")
                elif (why := position_problem(doc.pages[r.page - 1], cell, r, deps.terms)):
                    problems.append(f"result {r.model} {r.cell} on page {r.page}: {why}")
            if r.trials_quote:
                check(r.trials_page or r.page, r.trials_quote, f"trials of {r.model}")
    if deps.terms is not None:
        collections = ", ".join(t.slug for t in deps.terms.of_kind("collection"))
        roles = ", ".join(t.slug for t in deps.terms.of_kind("roles"))
        for e in out.entities:
            if (e.kind == "dataset" and not any(deps.terms.find("collection", c) for c in e.collection)
                    and not infer_collection(f"{e.quote} {e.description}", deps.terms)
                    and not deps.terms.find("benchmarks", e.name)):
                problems.append(f"dataset {e.name}: collection must list at least one of: {collections}")
        for t in out.training:
            if not deps.terms.find("roles", t.role):
                problems.append(f"training {t.model} on {t.dataset}: role {t.role!r} must be one of: {roles}")
    return problems


def _drop_bad(deps: ChunkDeps, out: ChunkFacts) -> ChunkFacts:
    """Keep only the facts whose evidence is where the model said."""
    with pdfplumber.open(deps.pdf) as doc:
        def ok(page: int, quote: str) -> bool:
            return page in deps.pages and "[v" not in quote and bool(find_quote(doc.pages[page - 1], quote))
        out.entities = [e for e in out.entities if ok(e.page, e.quote)]
        out.training = [t for t in out.training if ok(t.page, t.quote)]
        results = []
        for r in out.results:
            if f"{r.page}:{r.cell}" not in deps.cells:
                continue
            if r.trials_quote and not ok(r.trials_page or r.page, r.trials_quote):
                r.trials, r.trials_quote, r.trials_page = None, "", None
            results.append(r)
        out.results = results
    return out


def make_agent(model, root: Path | None = None, settings: dict | None = None) -> Agent[ChunkDeps, ChunkFacts]:
    # Room for the answer: a reasoning model spends part of it thinking, and a server's default cap can run out
    # before the facts are written. KDB_MAX_TOKENS overrides it.
    settings = {"max_tokens": int(os.environ.get("KDB_MAX_TOKENS", "16000")), **(settings or {})}
    agent = Agent(model, deps_type=ChunkDeps, output_type=ChunkFacts, instructions=INSTRUCTIONS, retries=2,
                  model_settings=settings)

    @agent.output_validator
    def evidence_is_where_it_says(ctx: RunContext[ChunkDeps], out: ChunkFacts) -> ChunkFacts:
        problems = _problems(ctx.deps, out)
        if problems and ctx.retry < 1:  # one chance to fix it, then drop what is still wrong
            raise ModelRetry("Some facts have problems. Fix or drop these and return everything again:\n"
                             + "\n".join(problems[:25]))
        return _drop_bad(ctx.deps, out) if problems else out

    return agent


def _run(agent: Agent, prompt: str, deps: ChunkDeps, attempts: int = 5) -> ChunkFacts | None:
    """One chunk, waiting out rate limits and server errors. None when the chunk could not be read."""
    wait = 20
    for attempt in range(attempts):
        try:
            result = agent.run_sync(prompt, deps=deps)
        except ModelHTTPError as e:
            if e.status_code in (401, 402, 403):
                raise ServerRefused(f"the model server refused the request ({e.status_code}): {e.body}. "
                                    "Check the API key in the environment variable kdb.toml names, and the "
                                    "credit limit on the key.") from e
            if e.status_code == 429 and ("per-day" in str(e.body) or "free_tier_daily" in str(e.body)):
                raise DailyLimit("the API key has used all its free requests for today (OpenRouter's daily limit). "
                                 "It resets at midnight UTC; credits on the key raise the limit.") from e
            if e.status_code in (429, 500, 502, 503, 504) and attempt < attempts - 1:
                print(f"  pages {deps.pages}: server said {e.status_code}; waiting {wait}s", file=sys.stderr)
                time.sleep(wait)
                wait = min(wait * 2, 300)
                continue
            print(f"  pages {deps.pages}: skipped, {e}", file=sys.stderr)
            return None
        except ModelAPIError as e:  # no answer at all, such as a dropped connection: wait and try again
            if attempt < attempts - 1:
                print(f"  pages {deps.pages}: {e.message}; trying again in {wait}s", file=sys.stderr)
                time.sleep(wait)
                wait = min(wait * 2, 300)
                continue
            print(f"  pages {deps.pages}: skipped, {e.message}", file=sys.stderr)
            return None
        except UnexpectedModelBehavior as e:
            if "token limit" in str(e).lower() and len(deps.pages) > 1:
                raise TooLong(str(e)) from e  # the same pages would run out again: split them instead
            if attempt < 2:  # a provider hiccup, such as finish_reason 'error': try the chunk again
                print(f"  pages {deps.pages}: no usable answer, trying again ({str(e)[:120]})", file=sys.stderr)
                time.sleep(10)
                continue
            print(f"  pages {deps.pages}: skipped, the model gave no usable answer ({str(e)[:200]})", file=sys.stderr)
            return None
        sent = guard.estimate(INSTRUCTIONS + prompt)
        usage = result.usage() if callable(result.usage) else result.usage
        got = usage.input_tokens or 0
        if got and got < 0.5 * sent:
            print(f"  pages {deps.pages}: warning, about {sent} tokens sent but the server read {got}; "
                  "it may have cut the prompt", file=sys.stderr)
        return result.output
    return None


# --- reading the paper ---

def register(ctx: Context, pdf: Path, origin: str | None = None) -> Paper:
    """The PDF in kdb.media. Registering the same file again changes nothing."""
    pdf = Path(pdf).absolute()
    RegisterMedia().submit(ctx, {"path": str(pdf), "origin": origin or f"https://arxiv.org/abs/{pdf.stem}"})
    return Paper(pdf, sha256_of(pdf.read_bytes()))


def pages_of(pdf: Path) -> list[tuple[int, str, dict[str, Cell]]]:
    """Every page worth reading, with its text and table numbers. Bibliography pages are left out."""
    out, after_refs = [], False
    with pdfplumber.open(pdf) as doc:
        for n, page in enumerate(doc.pages, start=1):
            text, cells = render_page(page, n)
            if not looks_like_references(text, after_refs):
                out.append((n, text, cells))
            after_refs = after_refs or has_references_heading(text)
    return out


def _context_note(terms: Terms, known: list[str], presented: list[str]) -> str:
    note = ["Terms you may use:", terms.prompt()]
    if presented:
        note.append(f"This paper presents: {', '.join(presented)}.")
    if known:
        note.append("Models and datasets already in the kDB (use these names when the paper means the same thing): "
                    + "; ".join(known[:250]))
    return "\n".join(note)


def read_paper(ctx: Context, paper: Paper, agent: Agent, context: int, pages_per_chunk: int = 3) -> Read:
    terms = Terms(load_terms(ctx.root))
    known = [r["title"] for r in _rows(ctx, "models", "title") + _rows(ctx, "datasets", "title")]
    pages = pages_of(paper.pdf)
    read = Read()
    answered = 0

    def take(out: ChunkFacts, cells: dict[str, Cell]):
        nonlocal answered
        answered += 1
        if out.paper_title and not read.title:
            read.title = out.paper_title.strip()
        for name in out.presented_models:
            if name.strip() and normalize_name(name) not in {normalize_name(p) for p in read.presented}:
                read.presented.append(name.strip())
        read.entities += out.entities
        read.training += out.training
        read.results += out.results
        read.cells.update(cells)

    texts = {n: t for n, t, _ in pages}

    def read_chunk(chunk, note: str = "") -> None:
        cells = {k: v for _, _, c in chunk for k, v in c.items()}
        text = "\n".join(f"=== page {n} ===\n{t}" for n, t, _ in chunk)
        if note:
            text = f"{note}\n{text}"
        before = chunk[0][0] - 1
        if before in texts:  # a table can run on from the page before: show its end, which cannot be cited
            tail = "\n".join(re.sub(r"\[v\d+\]", "", texts[before]).splitlines()[-15:])
            text = f"=== end of page {before}, for context only: cite nothing from it ===\n{tail}\n{text}"
        prompt = _context_note(terms, known, read.presented) + "\n\n" + text
        guard.check(INSTRUCTIONS + prompt, context)
        nums = [n for n, _, _ in chunk]
        print(f"  reading pages {nums[0]}-{nums[-1]} of {pages[-1][0]}" if len(nums) > 1
              else f"  reading page {nums[0]} of {pages[-1][0]}", file=sys.stderr)
        try:
            out = _run(agent, prompt, ChunkDeps(paper.pdf, nums, cells, terms))
        except TooLong:
            print(f"  pages {nums[0]}-{nums[-1]}: the answer ran too long; reading them one at a time",
                  file=sys.stderr)
            for one in chunk:
                read_chunk([one], note)
            return
        if out is not None:
            take(out, cells)

    for start in range(0, len(pages), pages_per_chunk):
        chunk = pages[start:start + pages_per_chunk]
        try:
            read_chunk(chunk)
        except DailyLimit as e:
            print(f"  stopped at page {chunk[0][0]}: {e}", file=sys.stderr)
            if not answered:
                raise
            print("  writing what was read so far; ingest the paper again later to read the rest", file=sys.stderr)
            break
    # A page with a large table that gave no result gets a second, single-page reading that says so.
    found = {r.page for r in read.results}
    for n, text, cells in pages:
        if n not in found and len(cells) >= 20 and TABLE_CAPTION.search(text):
            print(f"  page {n} has a table but gave no results; reading it again", file=sys.stderr)
            note = (f"Page {n} has a table of numbers. If it reports results (success rates of models on a "
                    "benchmark), return one result for every number in it. If it does not, return no results.")
            try:
                read_chunk([(n, text, cells)], note)
            except DailyLimit as e:
                print(f"  stopped: {e}", file=sys.stderr)
                break
    if pages and not answered:
        raise NothingRead(f"the model answered for none of the {len(pages)} pages of {paper.pdf.name}; nothing was written")
    return read


def ingest(ctx: Context, pdf: Path, agent: Agent, context: int, pages_per_chunk: int = 3,
           origin: str | None = None) -> Ingested:
    paper = register(ctx, pdf, origin)
    read = read_paper(ctx, paper, agent, context, pages_per_chunk)
    rows, dropped = write_rows(ctx, paper, read)
    contested, lines = find_contested(ctx, {paper.arxiv_id})
    for line in lines:
        print(f"  contested: {line}", file=sys.stderr)
    rows += contested
    return Ingested(paper, read.facts, rows, check(ctx, rows), dropped)


def fix_paper_titles(ctx: Context) -> list[str]:
    """Give every library paper in the lake its listed title, through one logged UpsertObjects.
    Returns what changed, as 'arxiv-id: old -> new'."""
    rows, changed = [], []
    for r in _rows(ctx, "papers", "title, arxiv_id"):
        want = TITLES.get(r["arxiv_id"] or "")
        if want and r["title"] != want:
            rows.append({"iri": r["iri"], "title": want})
            changed.append(f"{r['arxiv_id']}: {r['title']!r} -> {want!r}")
    if rows:
        params = {"class_iri": CLASSES + "paper", "rows": rows}
        UpsertObjects().submit(ctx, params, UpsertObjects().dry_run(ctx, params))
    return changed


def merge_variants(ctx: Context) -> list[str]:
    """Fold model rows whose name only adds a training setting ("OpenVLA fine-tuned") into the model they name.

    Results and training links are pointed at the model, the variant's name is kept as one of its aliases, and the
    variant row is deleted, all through logged actions. A variant with no model to fold into is renamed instead.
    Returns what changed."""
    models = _rows(ctx, "models", "title, aliases, description, model_class, evidence")
    by_name = {}
    for m in models:
        for n in [m["title"], *(m["aliases"] or [])]:
            if n and split_variant(n)[1] == "":
                by_name.setdefault(normalize_name(n), m)
    done, deletes = [], []
    for m in models:
        base, how = split_variant(m["title"] or "")
        if not how or not normalize_name(base):
            continue
        target = by_name.get(normalize_name(base))
        if target is None or target["iri"] == m["iri"]:  # nothing to fold into: give the row the model's own name
            aliases = list(dict.fromkeys([*(m["aliases"] or []), m["title"]]))
            _upsert(ctx, "model", [{"iri": m["iri"], "title": base, "aliases": aliases}])
            by_name[normalize_name(base)] = {**m, "title": base, "aliases": aliases}
            done.append(f"renamed {m['title']!r} to {base!r}")
            continue
        results = _rows(ctx, "results", "model")
        moved = [{"iri": r["iri"], "model": target["iri"]} for r in results if r["model"] == m["iri"]]
        _upsert(ctx, "result", moved)
        links = [r for r in _rows(ctx, "trained_on", "model, dataset, role, evidence") if r["model"] == m["iri"]]
        have = {r["iri"] for r in _rows(ctx, "trained_on", "model")}
        new_links = []
        for l in links:
            iri = f"{ctx.iri_base}trained-on/{target['iri'].rsplit('/', 1)[-1]}/{l['dataset'].rsplit('/', 1)[-1]}"
            if iri not in have:
                ev = l["evidence"] if not isinstance(l["evidence"], str) else json.loads(l["evidence"])
                new_links.append({"iri": iri, "model": target["iri"], "dataset": l["dataset"], "role": l["role"],
                                  "evidence": ev})
        _upsert(ctx, "trained-on", new_links)
        if links:
            _delete(ctx, "trained-on", [l["iri"] for l in links], f"its model {m['title']} was folded into {target['title']}")
        deletes.append((m, target))
        done.append(f"folded {m['title']!r} into {target['title']!r}: {len(moved)} results, {len(links)} training links")
    for m, target in deletes:
        _delete(ctx, "model", [m["iri"]], f"{m['title']} is {target['title']} with a training setting in its name")
        fresh = next(r for r in _rows(ctx, "models", "title, aliases") if r["iri"] == target["iri"])
        aliases = list(dict.fromkeys([*(fresh["aliases"] or []), m["title"]]))
        _upsert(ctx, "model", [{"iri": target["iri"], "aliases": aliases}])
    return done


# --- contested claims ---

def _setting(title: str, model_title: str) -> str:
    """How a result was obtained, from its title: '' for the usual setting (fine-tuned on the benchmark), or the
    words that set it apart, such as 'zero-shot' or 'wrist camera and proprioception'."""
    head, _, rest = (title or "").partition(" on ")
    words = [split_variant(head)[1]]
    if "," in rest:
        words.append(rest.split(",", 1)[1])
    text = " ".join(w for w in words if w).lower()
    text = re.sub(r"\b(fine[\s-]?tuned|finetuned|ft)\b", "", text)  # LIBERO results are fine-tuned unless said
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _paper_of(result_iri: str) -> str:
    return result_iri.split("/results/")[-1].split("/")[0]


def find_contested(ctx: Context, papers: set[str] | None = None) -> tuple[list[str], list[str]]:
    """Write a contested row wherever papers report different numbers for one model under the same conditions.

    Two results contest each other only when they share the model, task, benchmark, suite, robot, perturbation,
    metric and setting. A paper that reports several numbers for one group (variants it does not tell apart in
    the conditions) is left out of that group. The claim is the oldest paper's number; disputed_by lists every
    later paper's number that differs from it. Nothing is overwritten: both rows stay as they were.
    With papers, only groups that include a result of those papers are written, as an ingest of one paper does.
    Returns the rows written, as contested/<iri>, and one line per contested row."""
    rows = _rows(ctx, "results", "model, task, benchmark, suite, embodiment, perturbation, metric, value, title, evidence")
    titles = {r["iri"]: r["title"] for r in _rows(ctx, "models", "title")}
    groups: dict[tuple, dict[str, list[dict]]] = {}
    for r in rows:
        if r["value"] is None:
            continue
        metric = " ".join(re.findall(r"[a-z]+", (r["metric"] or "").lower()))
        key = (r["model"], r["task"], r["benchmark"], r["suite"], r["embodiment"], r["perturbation"] or "", metric,
               _setting(r["title"], titles.get(r["model"], "")))
        groups.setdefault(key, {}).setdefault(_paper_of(r["iri"]), []).append(r)
    existing = {r["iri"]: r for r in _rows(ctx, "contested", "claim, disputed_by")}
    out, lines = [], []
    for key, by_paper in groups.items():
        single = {p: rs[0] for p, rs in by_paper.items() if len({round(x["value"], 2) for x in rs}) == 1}
        if len(single) < 2 or (papers and not papers & set(single)):
            continue
        order = sorted(single)  # arXiv ids sort by date
        claim = single[order[0]]
        disputing = [single[p] for p in order[1:] if abs(single[p]["value"] - claim["value"]) > 0.05]
        if not disputing:
            continue
        iri = f"{ctx.iri_base}contested/{claim['iri'].split('/results/')[-1].replace('/', '-')}"
        row = {"iri": iri, "claim": f"{claim['iri']}#evidence/0",
               "disputed_by": [f"{d['iri']}#evidence/0" for d in disputing]}
        evidence = []
        for r in [claim, *disputing]:
            ev = r["evidence"] if not isinstance(r["evidence"], str) else json.loads(r["evidence"])
            if ev:
                evidence.append(ev[0])
        row["evidence"] = evidence
        old = existing.get(iri)
        if old and old["claim"] == row["claim"] and list(old["disputed_by"] or []) == row["disputed_by"]:
            continue  # already written: an ingest that changes nothing writes nothing
        _upsert(ctx, "contested", [row])
        out.append(f"contested/{iri}")
        name = titles.get(claim["model"], "?")
        lines.append(f"{name}: {claim['value']} ({_paper_of(claim['iri'])}) disputed by "
                     + ", ".join(f"{d['value']} ({_paper_of(d['iri'])})" for d in disputing) + f"  [{claim['title']}]")
    return out, lines


def _upsert(ctx: Context, cls: str, rows: list[dict]):
    if rows:
        params = {"class_iri": CLASSES + cls, "rows": rows}
        UpsertObjects().submit(ctx, params, UpsertObjects().dry_run(ctx, params))


def _delete(ctx: Context, cls: str, iris: list[str], reason: str):
    if iris:
        params = {"class_iri": CLASSES + cls, "iris": iris, "reason": reason}
        DeleteObjects().submit(ctx, params, DeleteObjects().dry_run(ctx, params))


def check(ctx: Context, rows: list[str]) -> Checked:
    """okf-validate and okf-ground on these rows only, so an error an earlier ingest left does not fail this one."""
    return KdbTools(ctx.root, ctx=ctx).check_pages(rows) if rows else Checked()


# --- turning facts into rows ---

def _rows(ctx: Context, table: str, columns: str) -> list[dict]:
    try:
        cur = ctx.lake.con.execute(f'SELECT iri, {columns} FROM "{table}"')
    except Exception:
        return []
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def slug(name: str) -> str:
    s = name.replace("π", "pi").replace("Π", "pi").lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-") or "unnamed"


def clean_name_keep(name: str) -> str:
    """The name without 'ours', keeping a training setting written into it."""
    name = re.sub(r"\(\s*ours\s*\)|\bours\b\s*[:\-]?", "", name, flags=re.I).strip(" *†‡:-")
    return re.sub(r"\s+", " ", name)


def clean_name(name: str) -> str:
    """The model's own name: no training setting ("fine-tuned") and no "ours"."""
    return clean_name_keep(split_variant(re.sub(r"\s+", " ", name.strip()))[0])


# How a model was trained for one experiment, which papers often write into the model's name: "OpenVLA fine-tuned",
# "Diffusion Policy (from scratch)". It is the same model, so the words belong in the result, not in a new row.
_HOW = r"fine[\s-]?tuned|finetuned|from[\s-]scratch|scratch|zero[\s-]?shot|pre[\s-]?trained|pretrained"
_TRAILING = re.compile(rf"[\s,]*[(\[]?\s*(?<![A-Za-z0-9])({_HOW}|ft)\s*[)\]]?$", re.I)  # not the FT of OpenVLA-OFT
_LEADING = re.compile(rf"^\s*({_HOW})\s+", re.I)


def split_variant(name: str) -> tuple[str, str]:
    """The model's own name and the training setting written into it: ('OpenVLA', 'fine-tuned')."""
    how = []
    for _ in range(3):
        m = _TRAILING.search(name) or _LEADING.search(name)
        if not m or len(name) - len(m.group(0)) < 2:
            break
        how.insert(0, m.group(1).strip().lower())
        name = (name[:m.start()] + name[m.end():]).strip(" -_,")
    return name, ", ".join(how)


def number(text: str) -> float | None:
    m = re.search(r"[-+−]?\d+(?:[.,]\d+)?", text)
    return float(m.group(0).replace(",", ".").replace("−", "-")) if m else None


class Registry:
    """Models and datasets by every name they go by, across the lake and this paper."""

    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.rows: dict[str, dict] = {}  # iri -> row as stored or as it will be written
        self.kind: dict[str, str] = {}  # iri -> models or datasets
        self.by_name: dict[str, str] = {}  # normalized name -> iri
        self.changed: dict[str, dict] = {}  # iri -> the patch to write
        for table, cols in (("models", "title, aliases, description, model_class, evidence"),
                            ("datasets", "title, aliases, description, collection, evidence")):
            for r in _rows(ctx, table, cols):
                self.rows[r["iri"]] = r
                self.kind[r["iri"]] = table
                for n in [r["title"], *(r.get("aliases") or [])]:
                    if n and normalize_name(n):
                        self.by_name.setdefault(normalize_name(n), r["iri"])
        for r in _rows(ctx, "papers", "title"):
            if r["title"]:
                self.by_name.setdefault(normalize_name(r["title"]), r["iri"])
                self.kind[r["iri"]] = "papers"

    def find(self, name: str, table: str | None = None) -> str | None:
        iri = self.by_name.get(normalize_name(name))
        return iri if iri and (table is None or self.kind.get(iri) == table) else None

    def name_free(self, name: str, iri: str) -> bool:
        n = normalize_name(name)
        return bool(n) and n not in GENERIC and self.by_name.get(n, iri) == iri

    def patch(self, iri: str, **cols):
        self.changed.setdefault(iri, {"iri": iri}).update(cols)
        self.rows.setdefault(iri, {"iri": iri}).update(cols)

    def add(self, table: str, name: str) -> str | None:
        """A new row named name, or None when the name belongs to something else."""
        iri = f"{self.ctx.iri_base}{table}/{slug(name)}"
        if iri in self.rows or not self.name_free(name, iri):
            return None
        self.kind[iri] = table
        self.by_name[normalize_name(name)] = iri
        self.patch(iri, title=name)
        return iri

    def add_aliases(self, iri: str, names: list[str]):
        have = list(self.rows[iri].get("aliases") or [])
        title = self.rows[iri].get("title") or ""
        new = [a for a in names if a and normalize_name(a) != normalize_name(title)
               and normalize_name(a) not in {normalize_name(h) for h in have} and self.name_free(a, iri)]
        if new:
            for a in new:
                self.by_name[normalize_name(a)] = iri
            self.patch(iri, aliases=have + new)  # a list column is replaced whole: old and new


def _ref(paper: Paper, page: int, bbox: list[float], quote: str | None = None, value: str | None = None) -> dict:
    ref = {"sha256": paper.sha256, "page": page, "bbox": bbox}
    ref.update({"quote": quote} if quote is not None else {"value": value})
    return ref


def write_rows(ctx: Context, paper: Paper, read: Read) -> tuple[list[str], list[str]]:
    """Turn the facts into rows of the VLA tables, highlight their evidence and write them with UpsertObjects.

    Returns the rows written, each as <table>/<iri>, and the facts left out with the reason."""
    terms = Terms(load_terms(ctx.root))
    reg = Registry(ctx)
    dropped: list[str] = []
    marks: list[tuple] = []  # (page, text, comment, bbox) to highlight
    presented = [clean_name(p) for p in read.presented if clean_name(p)]

    with pdfplumber.open(paper.pdf) as doc:
        texts: dict[int, str] = {}

        def page_texts(page: int) -> str:
            if page not in texts:
                texts[page] = doc.pages[page - 1].extract_text() or ""
            return texts[page]

        def quote_ref(page: int, quote: str, comment: str) -> dict | None:
            boxes = find_quote(doc.pages[page - 1], quote) if 1 <= page <= len(doc.pages) else []
            if not boxes:
                return None
            marks.append((page, quote, comment, boxes[0]))
            return _ref(paper, page, boxes[0], quote=quote)

        def value_ref(cell: Cell, comment: str) -> dict | None:
            boxes = [b for b in find_quote(doc.pages[cell.page - 1], cell.text, allow_gaps=True)
                     if _overlaps(b, cell.bbox)]
            if not boxes:
                return None
            marks.append((cell.page, cell.text, comment, boxes[0]))
            return _ref(paper, cell.page, boxes[0], value=cell.text)

        def resolve_model(name: str) -> str | None:
            name = clean_name(name)
            if normalize_name(name) in SELF_NAMES or not name:
                name = presented[0] if presented else ""
            if not name or any(terms.find(kind, name) for kind in ("benchmarks", "embodiments")):
                return None  # a benchmark or a robot is a term, never a model
            return reg.find(name, "models") or reg.add("models", name)

        # Models and datasets.
        for e in read.entities:
            table = "models" if e.kind == "model" else "datasets"
            name = clean_name(e.name)
            if normalize_name(name) in SELF_NAMES:
                name = presented[0] if presented else ""
            if not name:
                continue
            term = next((t for kind in ("benchmarks", "embodiments") if (t := terms.find(kind, name))), None)
            if term is not None:
                dropped.append(f"{e.kind} {name}: {term.label} is a term of the ontology, not a row")
                continue
            iri = reg.find(name, table) or next((reg.find(a, table) for a in e.aliases if reg.find(a, table)), None)
            collection = [t.iri for c in e.collection if (t := terms.find("collection", c))]
            if table == "datasets" and not collection:
                collection = [t.iri for t in infer_collection(f"{e.quote} {e.description}", terms)]
            if iri is None:
                if table == "datasets" and not collection:
                    dropped.append(f"dataset {name}: no collection method the terms name")
                    continue
                iri = reg.add(table, name)
                if iri is None:
                    dropped.append(f"{e.kind} {name}: the name already belongs to another row")
                    continue
            row = reg.rows[iri]
            reg.add_aliases(iri, [clean_name(a) for a in e.aliases])
            if not row.get("evidence") and not reg.changed.get(iri, {}).get("evidence"):
                ref = quote_ref(e.page, e.quote, iri.rsplit("/", 1)[-1])
                if ref:
                    reg.patch(iri, description=e.description.strip(), evidence=[ref])
            if table == "models" and e.is_vla and not row.get("model_class") and VLA_TERM in terms.all:
                reg.patch(iri, model_class=terms.all[VLA_TERM].iri)
            if table == "datasets" and collection and not row.get("collection"):
                reg.patch(iri, collection=collection)

        # Training links.
        existing_links = {r["iri"] for r in _rows(ctx, "trained_on", "model")}
        links: dict[str, dict] = {}
        for t in read.training:
            model = resolve_model(t.model)
            dataset = reg.find(clean_name(t.dataset), "datasets")
            role = terms.find("roles", t.role)
            if not (model and dataset and role):
                dropped.append(f"training {t.model} on {t.dataset}: "
                               + ("no such dataset row" if not dataset else "unknown role" if not role else "no model"))
                continue
            iri = f"{ctx.iri_base}trained-on/{model.rsplit('/', 1)[-1]}/{dataset.rsplit('/', 1)[-1]}"
            if iri in existing_links or iri in links:
                continue
            ref = quote_ref(t.page, t.quote, iri.split("trained-on/")[-1])
            if ref:
                links[iri] = {"iri": iri, "model": model, "dataset": dataset, "role": role.iri, "evidence": [ref]}

        # Results.
        results: dict[str, dict] = {}
        for r in read.results:
            how = split_variant(clean_name_keep(r.model))[1]
            if how:  # "OpenVLA fine-tuned": the setting goes into the result's title
                r.setting = ", ".join(x for x in (how, "" if _empty(r.setting) else r.setting.strip()) if x)
            cell = read.cells.get(f"{r.page}:{r.cell}")
            if cell is not None and number(r.value) != number(cell.text):
                dropped.append(f"result {r.model} {r.cell} p{r.page}: the model meant {r.value}, the id holds {cell.text}")
                continue
            row = _result_row(r, cell, terms, page_texts(cell.page) if cell else None)
            if not isinstance(row, str) and (why := position_problem(doc.pages[cell.page - 1], cell, r, terms)):
                row = why
            if isinstance(row, str):
                dropped.append(f"result {r.model} {r.cell} p{r.page}: {row}")
                continue
            model = resolve_model(r.model)
            if model is None:
                dropped.append(f"result {r.model} {r.cell} p{r.page}: no model")
                continue
            iri = f"{ctx.iri_base}results/{paper.arxiv_id}/p{r.page}-{r.cell}"
            if iri in results:
                continue
            ref = value_ref(cell, iri.split("results/")[-1])
            if ref is None:
                dropped.append(f"result {r.model} {r.cell} p{r.page}: value not found where the table has it")
                continue
            evidence = [ref]
            if r.trials and r.trials_quote:
                tref = quote_ref(r.trials_page or r.page, r.trials_quote, "trials")
                if tref:
                    evidence.append(tref)
            reported = len(evidence) > 1
            mname = reg.rows[model].get("title") or r.model
            suite = terms.all[row["suite_key"]].label
            title = f"{mname} on {suite}" + ("" if _empty(r.setting) else f", {r.setting.strip()}")
            results[iri] = {"iri": iri, "title": title, "model": model, **row["cols"],
                            "trials": r.trials if reported else None, "trials_reported": reported,
                            "value": number(cell.text), "metric": r.metric or "success rate (%)", "evidence": evidence}

    # Highlight every quote and value once, then register the highlighted copy. A highlight already in the copy,
    # from okf-seed or an earlier ingest, is not drawn again, so ingesting a paper twice changes nothing.
    marked = ctx.root / "annotated" / paper.pdf.name
    have = _highlights(marked)
    unique, seen = [], set()
    for m in marks:
        key = (m[0], tuple(m[3]))
        if key not in seen and not any(_same_box(m[3], h) for h in have.get(m[0], [])):
            seen.add(key)
            unique.append(m)
    found = highlight(paper.pdf, marked, unique) if unique else []
    missed = {(m[0], tuple(m[3])) for m, ok in zip(unique, found) if not ok}
    if marked.exists():  # registering the same bytes again changes nothing
        RegisterMedia().submit(ctx, {"path": f"annotated/{paper.pdf.name}", "origin": "highlights by kdb ingest",
                                     "annotates": paper.sha256})

    def good(evidence: list[dict]) -> list[dict]:
        return [e for e in evidence if (e["page"], tuple(e["bbox"])) not in missed]

    written: list[str] = []

    def upsert(cls: str, table: str, rows: list[dict]):
        if not rows:
            return
        params = {"class_iri": CLASSES + cls, "rows": rows}
        try:
            plan = UpsertObjects().dry_run(ctx, params)
        except Failed:  # one bad row refuses the batch: write the others one at a time
            for row in rows:
                one = {"class_iri": CLASSES + cls, "rows": [row]}
                try:
                    UpsertObjects().submit(ctx, one, UpsertObjects().dry_run(ctx, one))
                    written.append(f"{table}/{row['iri']}")
                except Failed as e:
                    dropped.append(f"{table} {row['iri']}: refused: {'; '.join(e.messages)}")
            return
        UpsertObjects().submit(ctx, params, plan)
        written.extend(f"{table}/{r['iri']}" for r in rows)

    # The paper itself.
    paper_iri = f"{ctx.iri_base}papers/{paper.arxiv_id}"
    stored = {r["iri"]: r["title"] for r in _rows(ctx, "papers", "title")}
    known_title = TITLES.get(paper.arxiv_id)
    if paper_iri not in stored:
        title = known_title or read.title or paper.arxiv_id
        row = {"iri": paper_iri, "title": title, "arxiv_id": paper.arxiv_id, "media": paper.sha256}
        if paper.arxiv_id in VERSIONS:
            row["version"] = VERSIONS[paper.arxiv_id]
        upsert("paper", "papers", [row])
    elif known_title and stored[paper_iri] != known_title:
        upsert("paper", "papers", [{"iri": paper_iri, "title": known_title}])
    elif stored[paper_iri] == paper.arxiv_id and read.title:  # an earlier run never read the title
        upsert("paper", "papers", [{"iri": paper_iri, "title": read.title}])

    for table, cls in (("models", "model"), ("datasets", "dataset")):
        rows = []
        for iri, patch in reg.changed.items():
            if reg.kind.get(iri) != table:
                continue
            if "evidence" in patch:
                patch["evidence"] = good(patch["evidence"])
                if not patch["evidence"]:
                    del patch["evidence"]
                    patch.pop("description", None)
            if len(patch) > 1:
                rows.append(patch)
        upsert(cls, table, rows)

    links = [l | {"evidence": good(l["evidence"])} for l in links.values()]
    upsert("trained-on", "trained_on", [l for l in links if l["evidence"]])
    rows = []
    for r in results.values():
        r["evidence"] = good(r["evidence"])
        if r["evidence"] and "value" in r["evidence"][0]:
            if r["trials_reported"] and len(r["evidence"]) < 2:
                r["trials_reported"], r["trials"] = False, None
            rows.append(r)
    upsert("result", "results", rows)
    return written, dropped


def _highlights(pdf: Path) -> dict[int, list[list[float]]]:
    """The boxes of the highlights already in an annotated copy, by page."""
    out: dict[int, list[list[float]]] = {}
    if not pdf.exists():
        return out
    from pypdf import PdfReader
    for n, page in enumerate(PdfReader(pdf).pages, start=1):
        for a in page.get("/Annots") or []:
            a = a.get_object()
            if a.get("/Subtype") == "/Highlight" and "/Rect" in a:
                out.setdefault(n, []).append([float(v) for v in a["/Rect"]])
    return out


def _same_box(a, b, tol: float = 1.0) -> bool:
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def _overlaps(a: list[float], b: list[float], slack: float = 1.5) -> bool:
    return not (a[2] < b[0] - slack or b[2] < a[0] - slack or a[3] < b[1] - slack or b[3] < a[1] - slack)


TABLE_CAPTION = re.compile(r"\bTable\s*(\d+|[IVX]+\b)|\bTABLE\s*(\d+|[IVX]+\b)")
AVERAGE_WORDS = {"total", "avg", "avg.", "average", "mean", "overall", "all"}
_NUMERIC = re.compile(r"^[(\[]?[-+−↓↑]?\d")


def cell_position(page, cell: Cell) -> tuple[str, str]:
    """The column header printed above a table value and the row label at the start of its line, read from the
    page itself, so the code can check what the model says about the value."""
    header, label, _ = cell_words(page, cell)
    return header, label


def cell_words(page, cell: Cell) -> tuple[str, str, list[str]]:
    """The header, the row label, and every word of the cell's column above it and of its row before it."""
    words = page.extract_words()
    x0, top, x1, bottom = cell.bbox[0], page.height - cell.bbox[3], cell.bbox[2], page.height - cell.bbox[1]
    above = [w for w in words if w["bottom"] <= top + 1 and w["x0"] < x1 + 2 and w["x1"] > x0 - 2
             and not _NUMERIC.match(w["text"]) and top - w["bottom"] < 400]
    header = max(above, key=lambda w: w["bottom"])["text"] if above else ""
    middle = (top + bottom) / 2
    line = sorted((w for w in words if abs((w["top"] + w["bottom"]) / 2 - middle) < 3), key=lambda w: w["x0"])
    label = line[0]["text"] if line and line[0]["x1"] < x0 else ""
    near = [w["text"] for w in above] + [w["text"] for w in line if w["x1"] < x0]
    return header, label, near


def position_problem(page, cell: Cell, r: "Result", terms: Terms) -> str | None:
    """Why the value's column or row says the model misread it: an average, or another perturbation."""
    header, label, near = cell_words(page, cell)
    for word, where in ((header, "column"), (label, "row")):
        if word.strip(":").lower() in AVERAGE_WORDS:
            return f"{cell.text} is in the {word} {where}, an average over other numbers: skip it"
    suite = terms.find("benchmarks", r.suite) if not _empty(r.suite) else None
    if suite is not None and suite.broader and suite.slug != "libero-plus":  # a suite of a benchmark
        names = {_squash(n) for n in (suite.label, *suite.alt_labels) if _squash(n)}
        if not any(n in _squash(w) for w in near for n in names):
            return (f"{cell.text} is not in a row or column named {suite.label}: a number for all suites, or for "
                    "the benchmark as a whole, has no suite; for LIBERO-Plus, give suite LIBERO-Plus")
    column = terms.find("perturbations", header) if header else None
    given = None if _empty(r.perturbation) else terms.find("perturbations", r.perturbation)
    if column is not None and (given is None or given.key != column.key):
        return f"{cell.text} is in the {header} column: its perturbation is {column.slug}"
    if header.lower() in ("original", "clean", "unperturbed") and given is not None:
        return f"{cell.text} is in the {header} column: it has no perturbation"
    return None


def _empty(value: str | None) -> bool:
    """A field the model left empty, including the words it writes for nothing."""
    return value is None or value.strip().lower() in ("", "null", "none", "n/a", "na", "-", "unknown", "original",
                                                      "clean", "unperturbed", "no perturbation", "baseline")


# How a dataset was collected, read from its own quote and description when the model names no term.
COLLECTION_WORDS = [("teleoperat", "teleoperation"), ("scripted", "scripted-policy"),
                    ("cross-embodiment", "cross-embodiment-pooling"), ("pooling", "pooled"), ("pooled", "pooled"),
                    ("aggregat", "pooled"), ("existing robot datasets", "pooled"), ("existing datasets", "pooled"),
                    ("in simulation", "simulated"), ("simulated", "simulated"), ("synthetic", "simulated"),
                    ("human demonstration", "human-collected"), ("crowdsourc", "human-collected"),
                    ("collected by", "human-collected"), ("human-collected", "human-collected")]


def infer_collection(text: str, terms: Terms) -> list:
    text = text.lower()
    found = []
    for word, slug in COLLECTION_WORDS:
        t = terms.find("collection", slug)
        if word in text and t is not None and t not in found:
            found.append(t)
    return found


DEFAULT_EMBODIMENT = {"libero": "franka-panda", "calvin": "franka-panda", "libero-plus": "franka-panda"}


def _named_on(term, page_text: str) -> bool:
    """Whether the page writes the term's name: its label or an alt label. A name in capitals, such as SIMPLER,
    must be in capitals on the page too, so the word 'simpler' does not count."""
    lower, cased = _squash(page_text), _squash(page_text, keep_case=True)
    for name in {term.label, *term.alt_labels}:
        letters = [c for c in name if c.isalpha()]
        if letters and all(c.isupper() for c in letters):
            if _squash(name, keep_case=True) in cased:
                return True
        elif _squash(name) and _squash(name) in lower:
            return True
    return False


def _squash(text: str, keep_case: bool = False) -> str:
    return "".join(c for c in (text if keep_case else text.lower()) if c.isalnum())


def _result_row(r: Result, cell: Cell | None, terms: Terms, page_text: str | None = None) -> dict | str:
    """The condition columns of a result as term IRIs, or why the result cannot be written.

    With page_text (the text of the number's page), the benchmark and the suite must be named on the page of the
    number, so a model cannot file a real-robot table under a benchmark the page never mentions."""
    if cell is None:
        return "no such number"
    if number(cell.text) is None:
        return f"{cell.text!r} is not a number"
    metric = (r.metric or "").lower()
    if ("%" in metric or "rate" in metric) and not 0 <= number(cell.text) <= 100:
        return f"{cell.text} cannot be a {r.metric}: a rate is between 0 and 100, so this number is a count or another " \
               "quantity; skip it"
    bench = terms.find("benchmarks", r.benchmark)
    if bench is None:
        return f"benchmark {r.benchmark!r} is not a term"
    # The benchmark is the top of the term's broader chain, except LIBERO-Plus, which sits under LIBERO but is
    # its own benchmark. A suite is a narrower term of the benchmark, or the benchmark when it has no suites.
    root = bench
    while root.broader and root.slug != "libero-plus" and root.broader[0] in terms.all:
        root = terms.all[root.broader[0]]
    suite = terms.find("benchmarks", r.suite) or bench
    family = root if root.slug != "libero-plus" else terms.find("benchmarks", "libero") or root
    if suite.key not in (root.key, family.key) and family.key not in terms.ancestors(suite.key):
        return f"suite {r.suite!r} is not part of {root.label}"
    if root.slug == "libero" and suite.key == root.key:
        return ("a LIBERO number needs its suite, named in its row or column; a number over all suites is an "
                "average: skip it (for the LIBERO-Plus benchmark, the suite is LIBERO-Plus)")
    if page_text is not None:
        if not TABLE_CAPTION.search(page_text):
            return (f"page {cell.page} has no table, only figures or text: a number read off a chart or a sentence is "
                    "not a table result; skip it")
        if not _named_on(root, page_text):
            return (f"page {cell.page} never names {root.label}, so this number is not a {root.label} result; "
                    "skip results that are not from a named benchmark, such as real-robot experiments")
        if suite.key != root.key and not _named_on(suite, page_text):
            return f"page {cell.page} never names the suite {suite.label}"
    task = (None if _empty(r.task) else terms.find("tasks", r.task)) or terms.all.get(
        "robotics/tasks/long-horizon-manipulation" if suite.slug == "libero-long" else "robotics/tasks/manipulation")
    if task is None:
        return "no task term"
    emb = (None if _empty(r.embodiment) else terms.find("embodiments", r.embodiment)) \
        or terms.find("embodiments", DEFAULT_EMBODIMENT.get(root.slug, ""))
    if emb is None and page_text is not None:  # SIMPLER has a Google Robot and a WidowX setup: the page says which
        named = [t for t in terms.of_kind("embodiments") if _named_on(t, page_text)]
        emb = named[0] if len(named) == 1 else None
    if emb is None:
        return "no robot term"
    pert = None if _empty(r.perturbation) else terms.find("perturbations", r.perturbation)
    if not _empty(r.perturbation) and pert is None:
        return f"perturbation {r.perturbation!r} is not a term"
    cols = {"task": task.iri, "benchmark": root.iri, "suite": suite.iri, "embodiment": emb.iri}
    if pert:
        cols["perturbation"] = pert.iri
    return {"cols": cols, "suite_key": suite.key}
