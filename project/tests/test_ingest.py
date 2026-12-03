"""ingest end to end, offline: a two-column paper with side-by-side tables, a scripted model, the real checks."""

import shutil
from pathlib import Path

import pdfplumber
import pytest
from fpdf import FPDF
from pydantic_ai.messages import ModelResponse, RetryPromptPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from kdb_tools import ground as G
from kdb_tools import validate as V
from kdb_tools.report import Report
from kdb_tools.seed import seed_action
from kdbagent import cli, ingest
from kdbagent import lake as KL
from kdbagent.layout import render_page

STARTER = Path(__file__).resolve().parents[1]
TEAM = "team-7"
LEFT = ["OpenVLA is a 7B vision-language-action model.",
        "OpenVLA is trained on the Open X-Embodiment dataset.",
        "Open X-Embodiment pools 60 existing robot datasets."]
RIGHT = ["We present FastVLA, a faster policy.", "Each number is averaged over 500 trials.",
         "Table 1: LIBERO success rates."]
TABLE_A = [("Method", "Spatial", "Long"), ("OpenVLA", "84.7", "53.7"), ("Ours", "97.6", "94.5")]
TABLE_B = [("Method", "Spatial", "Long"), ("Octo", "78.9", "51.1"), ("Diffusion", "78.3", "50.5")]
TERMS = {  # (ontology, kind, slug, label, broader): the sentence on page 2 that defines it
    ("robotics", "tasks", "manipulation", "Robot manipulation", None): "Manipulation means moving objects.",
    ("robotics", "tasks", "long-horizon-manipulation", "Long-horizon manipulation", "manipulation"):
        "Long-horizon tasks chain several steps.",
    ("robotics", "benchmarks", "libero", "LIBERO", None): "LIBERO is a benchmark for lifelong learning.",
    ("robotics", "benchmarks", "libero-spatial", "LIBERO-Spatial", "libero"): "LIBERO-Spatial varies the layout.",
    ("robotics", "benchmarks", "libero-long", "LIBERO-Long", "libero"): "LIBERO-Long holds long tasks.",
    ("robotics", "benchmarks", "calvin", "CALVIN", None): "CALVIN chains language tasks.",
    ("robotics", "perturbations", "camera-viewpoints", "Camera viewpoints", None): "Camera views can shift.",
    ("robotics", "embodiments", "franka-panda", "Franka Emika Panda", None): "The robot is a Franka Panda arm.",
    ("robotics", "models", "vision-language-action-model", "Vision-language-action model", None):
        "A VLA model maps images and language to actions.",
    ("datasets", "collection", "pooled", "Pooled from existing datasets", None): "Pooled data merges datasets.",
    ("datasets", "roles", "pretraining", "Pretraining", None): "Pretraining comes before fine-tuning.",
}

ALTS = {"libero-spatial": ["Spatial"], "libero-long": ["Long"]}  # as in the real seed


def scripted(*outputs):
    seen = []

    def respond(messages, info: AgentInfo) -> ModelResponse:
        seen.extend(p.content for m in messages for p in m.parts if isinstance(p, RetryPromptPart))
        out = outputs[min(respond.calls, len(outputs) - 1)]
        respond.calls += 1
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, out)])

    respond.calls = 0
    return FunctionModel(respond), seen


@pytest.fixture
def project(tmp_path, monkeypatch):
    pdf = FPDF(unit="pt", format="letter")
    pdf.set_font("Helvetica", size=9)
    pdf.add_page()  # page 1: two columns, and two tables side by side
    for n, line in enumerate(LEFT):
        pdf.text(54, 100 + 14 * n, line)
    for n, line in enumerate(RIGHT):
        pdf.text(320, 100 + 14 * n, line)
    for n, (a, b) in enumerate(zip(TABLE_A, TABLE_B)):
        y = 200 + 14 * n
        for x, v in zip((54, 140, 200), a):
            pdf.text(x, y, v)
        for x, v in zip((320, 410, 470), b):
            pdf.text(x, y, v)
    pdf.add_page()  # page 2: the term definitions
    for n, quote in enumerate(TERMS.values()):
        pdf.text(72, 100 + 14 * n, quote)
    root = tmp_path / "project"
    path = root / "kdb" / "papers" / "2502.19645.pdf"
    path.parent.mkdir(parents=True)
    pdf.output(str(path))
    shutil.copyfile(STARTER / "kdb.toml.example", root / "kdb.toml")
    monkeypatch.chdir(root)
    assert cli.main(["--config", str(root / "kdb.toml"), "lake", "init", "--team", TEAM]) == 0
    c = KL.open_context(root / "kdb.toml", root / "kdb", model="scripted")
    for onto, base in (("robotics", "https://kdb.aegean.ai/robotics/"), ("datasets", "https://kdb.aegean.ai/datasets/")):
        terms = [{"slug": s, "kind": k, "pref_label": label, **({"broader": [b]} if b else {}),
                  **({"alt_labels": ALTS[s]} if s in ALTS else {}),
                  "scope": [{"text": f"{label} is a term.", "quote": {"paper": "p", "page": 2, "text": q}}]}
                 for (o, k, s, label, b), q in TERMS.items() if o == onto]
        spec = {"domain": onto, "base_iri": base, "title": onto, "description": "test", "papers": {"p": "2502.19645"},
                "terms": terms}
        report = Report("test", extra={"written": [], "terms": 0, "types": 0})
        seed_action(c, onto, spec, report)
        assert report.findings == []
    yield c, path
    c.lake.close()


def test_side_by_side_tables_are_read_apart(project):
    _, pdf = project
    with pdfplumber.open(pdf) as doc:
        text, cells = render_page(doc.pages[0], 1)
    lines = text.splitlines()
    assert any(l.startswith("OpenVLA | 84.7[v") for l in lines)
    assert not any("OpenVLA" in l and "Octo" in l for l in lines)  # the two tables are not merged
    assert lines.index(LEFT[0]) < lines.index(RIGHT[0])  # the left column is read first


def ids(pdf: Path) -> dict[str, str]:
    with pdfplumber.open(pdf) as doc:
        _, cells = render_page(doc.pages[0], 1)
    by_text = {}
    for k, c in cells.items():
        by_text.setdefault(c.text, k.split(":")[1])
    return by_text


def facts(pdf: Path, bad_quote: bool = False) -> dict:
    v = ids(pdf)
    value = {vid: text for text, vid in v.items()}
    result = {"page": 1, "benchmark": "LIBERO", "metric": "success rate (%)"}
    return {
        "paper_title": "FastVLA: A Test Paper", "presented_models": ["FastVLA"],
        "entities": [
            {"name": "OpenVLA", "kind": "model", "description": "A 7B VLA.", "quote": LEFT[0], "page": 1, "is_vla": True},
            {"name": "Open X-Embodiment", "kind": "dataset", "aliases": ["OXE"], "description": "Pooled robot data.",
             "quote": "Open X-Embodiment pools 60 robot datasets." if bad_quote else LEFT[2], "page": 1,
             "collection": ["pooled"]},
        ],
        "training": [{"model": "OpenVLA", "dataset": "OXE", "role": "pretraining", "quote": LEFT[1], "page": 1}],
        "results": [r | {"value": r.get("value") or value.get(r["cell"], "0")} for r in [
            {**result, "model": "OpenVLA", "cell": v["53.7"], "suite": "LIBERO-Long"},
            {**result, "model": "Ours", "cell": v["94.5"], "suite": "libero-long", "trials": 500,
             "trials_quote": RIGHT[1], "trials_page": 1},
            {**result, "model": "Octo", "cell": v["78.9"], "suite": "libero-spatial"},
            {**result, "model": "Octo", "cell": "v999", "suite": "Spatial"},  # no such number: dropped
            {**result, "model": "Octo", "cell": v["51.1"], "benchmark": "MetaWorld", "suite": "x"},  # not a term
            {**result, "model": "Diffusion", "cell": v["50.5"], "benchmark": "CALVIN", "suite": "CALVIN"},  # not on p1
            {**result, "model": "Diffusion", "cell": v["78.3"], "value": "97.6", "suite": "libero-spatial"},  # mixed up
        ]],
    }


def test_ingest_writes_grounded_rows_that_pass_both_checks(project):
    ctx, pdf = project
    model, seen = scripted(facts(pdf, bad_quote=True), facts(pdf))
    done = ingest.ingest(ctx, pdf, ingest.make_agent(model), context=32768)
    assert any("not on page 1" in str(s) for s in seen)  # the bad quote was sent back once
    assert any("MetaWorld" in str(s) and "not a term" in str(s) for s in seen)  # so was the unknown benchmark
    tables = sorted({r.split("/", 1)[0] for r in done.rows})
    assert tables == ["datasets", "models", "papers", "results", "trained_on"]
    assert done.checked.errors == [], done.checked.errors
    root = ctx.root
    assert V.validate(root, lake=ctx.lake).findings == []
    assert G.ground(root, lake=ctx.lake, store=ctx.store).findings == []

    con = ctx.lake.con
    assert set(con.execute("SELECT value FROM results").fetchall()) == {(53.7,), (94.5,), (78.9,)}
    ours = con.execute("SELECT m.title, r.trials, r.trials_reported FROM results r JOIN models m ON r.model = m.iri "
                       "WHERE r.value = 94.5").fetchone()
    assert ours == ("FastVLA", 500, True)  # "Ours" resolved to the presented model
    assert con.execute("SELECT aliases FROM datasets").fetchone()[0] == ["OXE"]
    assert any("holds 78.3, not 97.6" in str(s) for s in seen)  # a mixed-up id is sent back
    assert len(done.dropped) == 3, done.dropped  # MetaWorld, CALVIN (page 1 never names it), the mixed-up id
    assert any("never names CALVIN" in d for d in done.dropped)


def test_ingesting_again_changes_nothing(project):
    ctx, pdf = project
    ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    before = ctx.lake.snapshot()
    again = ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    assert ctx.lake.snapshot() == before, again.rows


def test_a_wrong_api_key_stops_at_once_and_writes_nothing(project):
    from pydantic_ai.exceptions import ModelHTTPError

    ctx, pdf = project
    calls = []

    def refuse(messages, info):
        calls.append(1)
        raise ModelHTTPError(401, "google/gemma-4-31b-it:free", {"message": "User not found.", "code": 401})

    before = ctx.lake.con.execute("SELECT count(*) FROM papers").fetchone()[0]
    with pytest.raises(ingest.ServerRefused, match="API key"):
        ingest.ingest(ctx, pdf, ingest.make_agent(FunctionModel(refuse)), context=32768)
    assert len(calls) == 1
    assert ctx.lake.con.execute("SELECT count(*) FROM papers").fetchone()[0] == before


def test_the_daily_limit_stops_reading_but_keeps_what_was_read(project):
    from pydantic_ai.exceptions import ModelHTTPError

    ctx, pdf = project
    good = facts(pdf)
    calls = []

    def respond(messages, info):
        calls.append(1)
        if len(calls) > 2:  # page 1 takes two calls: its answer, and the fix after one retry
            raise ModelHTTPError(429, "m:free", {"message": "Rate limit exceeded: free-models-per-day."})
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, good)])

    done = ingest.ingest(ctx, pdf, ingest.make_agent(FunctionModel(respond)), context=32768, pages_per_chunk=1)
    assert len(calls) == 3  # page 1 read, page 2 refused once, and no waiting
    assert any(r.startswith("results/") for r in done.rows)


def test_an_error_bar_is_not_a_result(tmp_path):
    pdf = FPDF(unit="pt", format="letter")
    pdf.set_font("Helvetica", size=9)
    pdf.add_page()
    for x, t in zip((54, 140, 160, 175, 230, 250, 265), ("Octo", "78.9", "\u00b1", "1.0", "85.7", "\u00b1", "0.9")):
        pdf.text(x, 100, t)
    path = tmp_path / "e.pdf"
    pdf.output(str(path))
    with pdfplumber.open(path) as doc:
        text, cells = render_page(doc.pages[0], 1)
    assert sorted(c.text for c in cells.values()) == ["78.9", "85.7"], text


def test_an_answer_that_runs_too_long_is_read_one_page_at_a_time(project):
    from pydantic_ai.exceptions import UnexpectedModelBehavior

    ctx, pdf = project
    good = facts(pdf)
    asked = []

    def respond(messages, info):
        prompt = str(messages[0].parts[-1].content)
        pages = prompt.count("=== page ")
        asked.append(pages)
        if pages > 1:
            raise UnexpectedModelBehavior("Model token limit (16000) exceeded before any response was generated.")
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, good if "=== page 1 ===" in prompt
                                                 else {"entities": [], "training": [], "results": []})])

    done = ingest.ingest(ctx, pdf, ingest.make_agent(FunctionModel(respond)), context=32768)
    assert asked[0] == 2 and 1 in asked[1:]  # both pages at once ran too long, then one at a time
    assert any(r.startswith("results/") for r in done.rows)


def test_benchmarks_are_not_rows_null_is_empty_and_collection_is_read_from_the_quote(project):
    ctx, pdf = project
    out = facts(pdf)
    out["entities"].append({"name": "LIBERO-Spatial", "kind": "dataset", "description": "A suite.",
                            "quote": LEFT[2], "page": 1, "collection": []})
    out["entities"][1]["collection"] = []  # the quote says "pools": the code infers pooled
    out["results"][0]["perturbation"] = "null"
    done = ingest.ingest(ctx, pdf, ingest.make_agent(scripted(out)[0]), context=32768)
    con = ctx.lake.con
    assert con.execute("SELECT count(*) FROM datasets WHERE title = 'LIBERO-Spatial'").fetchone()[0] == 0
    assert any("is a term of the ontology, not a row" in d for d in done.dropped)
    assert con.execute("SELECT collection FROM datasets WHERE title = 'Open X-Embodiment'").fetchone()[0] == \
        ["https://kdb.aegean.ai/datasets/collection/pooled"]
    assert con.execute("SELECT count(*) FROM results WHERE value = 53.7").fetchone()[0] == 1  # 'null' kept it
    assert done.checked.errors == []


def test_fix_titles_gives_each_paper_its_listed_title(project):
    from kdb_tools.actions.objects import UpsertObjects

    ctx, pdf = project
    ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    iri = f"{ctx.iri_base}papers/2502.19645"
    assert ctx.lake.con.execute("SELECT title FROM papers").fetchone()[0] == ingest.TITLES["2502.19645"]
    bad = {"class_iri": ingest.CLASSES + "paper", "rows": [{"iri": iri, "title": "presented_models"}]}
    UpsertObjects().submit(ctx, bad, UpsertObjects().dry_run(ctx, bad))
    assert ingest.fix_paper_titles(ctx) == [f"2502.19645: 'presented_models' -> {ingest.TITLES['2502.19645']!r}"]
    assert ctx.lake.con.execute("SELECT title FROM papers").fetchone()[0] == ingest.TITLES["2502.19645"]
    assert ingest.fix_paper_titles(ctx) == []


def test_a_simpler_result_takes_the_robot_its_page_names():
    from kdbagent.layout import Cell
    from kdbagent.terms import Term, Terms

    b = "robotics/benchmarks/"
    terms = Terms({t.key: t for t in [
        Term(b + "simpler", "i:simpler", "SIMPLER", ["SimplerEnv"]),
        Term("robotics/tasks/manipulation", "i:manip", "Robot manipulation"),
        Term("robotics/embodiments/widowx-250", "i:widowx", "WidowX 250", ["WidowX"]),
        Term("robotics/embodiments/google-robot", "i:google", "Google Robot", ["Everyday Robots"]),
    ]})
    r = ingest.Result(model="Octo", page=17, cell="v1", value="23.4", benchmark="SIMPLER", suite="SIMPLER")
    cell = Cell(17, "23.4", [0, 0, 1, 1])
    row = ingest._result_row(r, cell, terms, "Table 3: SIMPLER results on the WidowX robot (Bridge).")
    assert row["cols"]["embodiment"] == "i:widowx"
    both = ingest._result_row(r, cell, terms, "Table 4: SIMPLER on the WidowX and the Google Robot.")
    assert both == "no robot term"  # the page names both: no guessing


def test_ask_searches_cites_saves_shows_and_remembers(project, tmp_path):
    from kdbagent import answers, ask

    ctx, pdf = project
    ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    ours = f"{ctx.iri_base}results/2502.19645/p1-" + ids(pdf)["94.5"]
    claim = {"text": "FastVLA reaches 94.5% on LIBERO-Long.", "object": ours, "evidence": [0, 1]}
    seen_tools = []

    def respond(messages, info: AgentInfo) -> ModelResponse:
        returns = [p for m in messages for p in m.parts if type(p).__name__ == "ToolReturnPart"]
        retries = [p for m in messages for p in m.parts if isinstance(p, RetryPromptPart)]
        if not returns:  # first: search
            return ModelResponse(parts=[ToolCallPart("results", {"benchmark": "LIBERO", "suite": "LIBERO-Long"})])
        seen_tools.append(returns[-1].content)
        if not retries:  # then a claim with the wrong number
            bad = dict(claim, text="FastVLA reaches 97.6% on LIBERO-Long.")
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": True, "claims": [bad]})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": True, "claims": [claim]})])

    agent = ask.make_agent(FunctionModel(respond))
    run = ask.run(agent, ctx, "How well does FastVLA do on LIBERO-Long?")
    found = seen_tools[0]["rows"]
    assert {r["value"] for r in found} == {53.7, 94.5}  # the two LIBERO-Long results, nothing else
    out = run.output
    cites = ask.citations(ctx, out)
    printed = ask.render(out, cites)
    assert "table value 94.5" in printed and '"Each number is averaged over 500 trials."' in printed
    assert "arXiv 2502.19645, p. 1" in printed

    db = tmp_path / "history.sqlite"
    qid = answers.record(db, ctx, "How well does FastVLA do on LIBERO-Long?", out, cites, printed, "scripted",
                         run.usage, run.all_messages_json())
    iri, problems = answers.save(ctx, "How well does FastVLA do on LIBERO-Long?", out, cites)
    assert iri and problems == []
    answers.mark_saved(db, qid, iri)
    assert V.validate(ctx.root, lake=ctx.lake).findings == []
    assert G.ground(ctx.root, lake=ctx.lake, store=ctx.store).findings == []
    assert ctx.lake.con.execute("SELECT drew_on FROM analyses").fetchone()[0] == [ours]

    listed = answers.history(db)
    assert "#1" in listed and "94.5" in listed and "saved as" in listed and "lake snapshot" in listed
    assert "#1" in answers.history(db, "2502.19645") and answers.history(db, "2406.09246") == "no answers cite 2406.09246"

    png = answers.show(ctx, cites, tmp_path / "answers" / "q1.png")
    from PIL import Image
    assert png and Image.open(png).height > 100


def test_ask_says_when_the_lake_has_no_answer(project):
    from kdbagent import ask

    ctx, pdf = project
    ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    out = ask.answer(ask.make_agent(scripted({"answerable": False, "note": "No CALVIN result for FastVLA."})[0]),
                     ctx, "How does FastVLA do on CALVIN?")
    assert ask.render(out, []) == "The kDB does not contain the answer.\nNo CALVIN result for FastVLA."


def test_the_sql_tool_only_reads(project):
    from kdbagent import ask
    from kdb_tools.tools import KdbTools

    ctx, _ = project
    agent = ask.make_agent(scripted({"answerable": False})[0])
    sql = next(ts.tools["sql"] for ts in agent.toolsets if "sql" in getattr(ts, "tools", {}))
    fn = sql.function

    class C:
        deps = KdbTools(ctx.root, ctx=ctx)
    from pydantic_ai import ModelRetry
    for bad in ("DELETE FROM results", "SELECT 1; DROP TABLE results", "ATTACH 'x.db'"):
        with pytest.raises(ModelRetry):
            fn(C(), bad)
    assert fn(C(), "SELECT count(*) AS n FROM papers")["rows"] == [{"n": 0}]


def test_a_dropped_connection_is_tried_again(project, monkeypatch):
    from pydantic_ai.exceptions import ModelAPIError
    from kdbagent import ask

    ctx, pdf = project
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = []

    def flaky(messages, info):
        calls.append(1)
        if len(calls) == 1:
            raise ModelAPIError("m", "Connection error.")
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": False, "note": "x"})])

    assert ask.run(ask.make_agent(FunctionModel(flaky)), ctx, "q").output.answerable is False
    assert len(calls) == 2


def test_ask_verbose_prints_each_request_and_tool_call(project, capsys):
    from kdbagent import ask

    ctx, _ = project
    calls = []

    def respond(messages, info):
        calls.append(1)
        if len(calls) == 1:
            return ModelResponse(parts=[ToolCallPart("find", {"name": "OpenVLA"})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": False})])

    ask.run(ask.make_agent(FunctionModel(respond), verbose=True), ctx, "q")
    err = capsys.readouterr().err
    assert "[request 1] asking the model" in err and 'find({"name": "OpenVLA"})' in err and "[request 2]" in err


def test_tools_asked_for_together_take_turns_on_the_lake(project):
    from kdbagent import ask

    ctx, pdf = project
    ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    rows = [r[0] for r in ctx.lake.con.execute("SELECT iri FROM results").fetchall()]
    calls = []

    def respond(messages, info):
        calls.append(1)
        if len(calls) == 1:  # five tools in one turn, as Gemma did
            return ModelResponse(parts=[ToolCallPart("results", {"benchmark": "LIBERO"}),
                                        *[ToolCallPart("row", {"iri": iri}) for iri in rows]])
        returns = [p for m in messages for p in m.parts if type(p).__name__ == "ToolReturnPart"]
        assert len(returns) == 1 + len(rows) and all(r.content for r in returns)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": False})])

    for _ in range(5):  # a race shows up only now and then: try a few times
        calls.clear()
        ask.run(ask.make_agent(FunctionModel(respond)), ctx, "q")


def test_a_repeated_tool_call_is_told_it_has_the_answer(project):
    from kdbagent import ask

    ctx, pdf = project
    ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    returns = []

    def respond(messages, info):
        got = [p for m in messages for p in m.parts if type(p).__name__ == "ToolReturnPart"]
        if len(got) < 3:  # the same call three times, as Gemma did
            return ModelResponse(parts=[ToolCallPart("find", {"name": "OpenVLA"})])
        returns.extend(p.content for p in got)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": False})])

    ask.run(ask.make_agent(FunctionModel(respond)), ctx, "q")
    assert "repeated" not in returns[0] and "Do not call it again" in returns[1]["repeated"]
    assert returns[1]["result"] == returns[0]


def test_a_run_that_never_answers_stops_at_the_request_limit(project):
    from pydantic_ai.exceptions import UsageLimitExceeded
    from kdbagent import ask

    ctx, _ = project
    n = []

    def forever(messages, info):
        n.append(1)
        return ModelResponse(parts=[ToolCallPart("find", {"name": f"x{len(n)}"})])

    with pytest.raises(UsageLimitExceeded):
        ask.run(ask.make_agent(FunctionModel(forever)), ctx, "q")
    assert len(n) == 20


def test_a_training_setting_in_a_model_name_goes_into_the_result(project):
    ctx, pdf = project
    out = facts(pdf)
    out["results"][0]["model"] = "OpenVLA fine-tuned"
    done = ingest.ingest(ctx, pdf, ingest.make_agent(scripted(out)[0]), context=32768)
    con = ctx.lake.con
    assert con.execute("SELECT count(*) FROM models WHERE title ILIKE '%fine-tuned%'").fetchone()[0] == 0
    title, model = con.execute("SELECT r.title, m.title FROM results r JOIN models m ON r.model = m.iri "
                               "WHERE r.value = 53.7").fetchone()
    assert model == "OpenVLA" and "fine-tuned" in title
    assert done.checked.errors == []


def test_merge_variants_folds_a_model_split_by_its_training_setting(project):
    from kdb_tools.actions.objects import UpsertObjects

    ctx, pdf = project
    ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    con = ctx.lake.con
    openvla = con.execute("SELECT iri FROM models WHERE title = 'OpenVLA'").fetchone()[0]
    result = con.execute("SELECT iri FROM results WHERE model = ?", [openvla]).fetchone()[0]
    variant = f"{ctx.iri_base}models/openvla-fine-tuned"  # as an earlier build wrote it
    for cls, rows in (("model", [{"iri": variant, "title": "OpenVLA fine-tuned"}]),
                      ("result", [{"iri": result, "model": variant}])):
        p = {"class_iri": ingest.CLASSES + cls, "rows": rows}
        UpsertObjects().submit(ctx, p, UpsertObjects().dry_run(ctx, p))

    changed = ingest.merge_variants(ctx)
    assert changed == ["folded 'OpenVLA fine-tuned' into 'OpenVLA': 1 results, 0 training links"]
    assert con.execute("SELECT model FROM results WHERE iri = ?", [result]).fetchone()[0] == openvla
    assert con.execute("SELECT count(*) FROM models WHERE iri = ?", [variant]).fetchone()[0] == 0
    assert "OpenVLA fine-tuned" in con.execute("SELECT aliases FROM models WHERE iri = ?", [openvla]).fetchone()[0]
    assert V.validate(ctx.root, lake=ctx.lake).findings == []
    assert G.ground(ctx.root, lake=ctx.lake, store=ctx.store).findings == []
    assert ingest.merge_variants(ctx) == []


def test_ask_takes_the_iri_from_the_text_when_object_is_empty(project):
    from kdbagent import ask

    ctx, pdf = project
    ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    row = ctx.lake.con.execute("SELECT iri FROM results WHERE value = 53.7").fetchone()[0]
    claim = {"text": f"OpenVLA reaches 53.7% on LIBERO-Long [{row}, 0].", "object": "", "evidence": [0]}
    out = ask.answer(ask.make_agent(scripted({"answerable": True, "claims": [claim]})[0]), ctx, "q")
    assert out.claims[0].object == row
    assert ask.render(out, ask.citations(ctx, out)).splitlines()[0] == "1. OpenVLA reaches 53.7% on LIBERO-Long."


def test_a_benchmark_the_kdb_lacks_is_an_answer_not_an_error(project):
    from kdbagent import ask

    ctx, pdf = project
    ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    got = []

    def respond(messages, info):
        returns = [p for m in messages for p in m.parts if type(p).__name__ == "ToolReturnPart"]
        if not returns:
            return ModelResponse(parts=[ToolCallPart("results", {"model": "OpenVLA", "benchmark": "MetaWorld"})])
        got.append(returns[-1].content)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": False, "note": "no MetaWorld"})])

    out = ask.answer(ask.make_agent(FunctionModel(respond)), ctx, "OpenVLA on MetaWorld?")
    assert out.answerable is False
    assert got[0]["rows"] == [] and "does not contain it" in got[0]["note"] and "LIBERO" in got[0]["note"]


def test_results_compares_several_models_at_once(project):
    from kdbagent import ask

    ctx, pdf = project
    ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    agent = ask.make_agent(scripted({"answerable": False})[0])
    fn = next(ts.tools["results"] for ts in agent.toolsets if "results" in getattr(ts, "tools", {})).function

    class C:
        deps = ask.KdbTools(ctx.root, ctx=ctx)
    both = fn(C(), model="OpenVLA, FastVLA", suite="LIBERO-Long")
    assert {r["model"] for r in both["rows"]} == {"OpenVLA", "FastVLA"}
    one_missing = fn(C(), model=["OpenVLA", "MadeUpVLA"])
    assert one_missing["rows"] and "MadeUpVLA" in one_missing["note"]


def test_export_reads_the_catalog_after_closing_the_lake_and_restores(project, tmp_path, monkeypatch):
    from kdb_tools.export import restore
    from kdbagent.export import export

    ctx, pdf = project
    ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    snapshot = ctx.lake.snapshot()
    ctx.lake.close()
    cfg = KL.lake_config(ctx.root.parent / "kdb.toml")

    # Act like Windows: refuse to read the catalog while a lake has it open.
    import kdb_tools.lake as lakemod
    open_lakes = []
    real_open, real_close = lakemod.Lake.open, lakemod.Lake.close

    def tracked_open(*a, **k):
        lake = real_open(*a, **k)
        open_lakes.append(lake)
        return lake

    def tracked_close(self):
        if self in open_lakes:
            open_lakes.remove(self)
        return real_close(self)

    real_read = Path.read_bytes

    def windows_read(self):
        if self.name == Path(cfg.catalog).name and open_lakes:
            raise PermissionError(13, "Permission denied", str(self))
        return real_read(self)

    monkeypatch.setattr(lakemod.Lake, "open", tracked_open)
    monkeypatch.setattr(lakemod.Lake, "close", tracked_close)
    monkeypatch.setattr(Path, "read_bytes", windows_read)
    out = export(cfg, ctx.root, tmp_path / "drive")
    monkeypatch.undo()

    assert out.name == f"{TEAM}-{snapshot}"
    restored = restore(out, tmp_path / "restored")
    assert restored.team == TEAM


def second_paper(ctx, rows: list[tuple[str, str, str]], name: str = "2510.13626") -> Path:
    """A later paper with one LIBERO table: (model, Spatial, Long) per row."""
    pdf = FPDF(unit="pt", format="letter")
    pdf.set_font("Helvetica", size=9)
    pdf.add_page()
    pdf.text(54, 80, "Table 2: LIBERO results, rerun by us.")
    for n, row in enumerate([("Method", "Spatial", "Long"), *rows]):
        for x, v in zip((54, 140, 200), row):
            pdf.text(x, 100 + 14 * n, v)
    path = ctx.root / "papers" / f"{name}.pdf"
    pdf.output(str(path))
    return path


def test_a_later_paper_that_reports_a_different_number_is_contested(project):
    ctx, pdf = project
    ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    later = second_paper(ctx, [("OpenVLA", "84.7", "50.0")])
    with pdfplumber.open(later) as doc:
        _, cells = render_page(doc.pages[0], 1)
    v = {c.text: k.split(":")[1] for k, c in cells.items()}
    base = {"page": 1, "benchmark": "LIBERO", "model": "OpenVLA"}
    out = {"results": [{**base, "cell": v["50.0"], "value": "50.0", "suite": "LIBERO-Long"},
                       {**base, "cell": v["84.7"], "value": "84.7", "suite": "LIBERO-Spatial"}]}
    done = ingest.ingest(ctx, later, ingest.make_agent(scripted(out)[0]), context=32768)

    con = ctx.lake.con
    rows = con.execute("SELECT iri, claim, disputed_by FROM contested").fetchall()
    assert len(rows) == 1  # LIBERO-Long differs (53.7 then 50.0); LIBERO-Spatial is not in the first paper's facts
    iri, claim, disputed = rows[0]
    assert "/results/2502.19645/" in claim and claim.endswith("#evidence/0")
    assert len(disputed) == 1 and "/results/2510.13626/" in disputed[0]
    assert f"contested/{iri}" in done.rows and done.checked.errors == []
    assert V.validate(ctx.root, lake=ctx.lake).findings == []
    assert G.ground(ctx.root, lake=ctx.lake, store=ctx.store).findings == []
    assert ingest.find_contested(ctx) == ([], [])  # written once: running again writes nothing


def test_numbers_under_a_perturbation_do_not_contest_clean_ones(project):
    from kdb_tools.actions.objects import UpsertObjects

    ctx, pdf = project
    ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    r = ctx.lake.con.execute("SELECT model, task, benchmark, suite, embodiment, evidence FROM results "
                             "WHERE value = 53.7").fetchone()
    import json
    camera = "https://kdb.aegean.ai/robotics/perturbations/camera-viewpoints"
    perturbed = {"iri": f"{ctx.iri_base}results/2510.13626/p1-v1", "title": "OpenVLA on LIBERO-Long",
                 "model": r[0], "task": r[1], "benchmark": r[2], "suite": r[3], "embodiment": r[4],
                 "perturbation": camera, "value": 20.0, "metric": "success rate (%)", "trials_reported": False,
                 "evidence": json.loads(r[5]) if isinstance(r[5], str) else r[5]}
    p = {"class_iri": ingest.CLASSES + "result", "rows": [perturbed]}
    UpsertObjects().submit(ctx, p, UpsertObjects().dry_run(ctx, p))
    assert ingest.find_contested(ctx) == ([], [])  # 20.0 under camera shifts is not a rival of the clean 53.7
    assert V.validate(ctx.root, lake=ctx.lake).findings == []


def test_findings_lists_what_the_later_paper_changed_and_what_it_disputes(project):
    from kdbagent.findings import draft

    ctx, pdf = project
    ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    before = ctx.lake.snapshot()
    later = second_paper(ctx, [("OpenVLA", "84.7", "50.0")])
    with pdfplumber.open(later) as doc:
        _, cells = render_page(doc.pages[0], 1)
    v = {c.text: k.split(":")[1] for k, c in cells.items()}
    out = {"results": [{"page": 1, "benchmark": "LIBERO", "model": "OpenVLA", "cell": v["50.0"], "value": "50.0",
                        "suite": "LIBERO-Long"}]}
    ingest.ingest(ctx, later, ingest.make_agent(scripted(out)[0]), context=32768)
    ctx.lake.close()
    text = draft(KL.lake_config(ctx.root.parent / "kdb.toml"), ctx.root, before, "LIBERO-Plus")
    assert "# Findings: ingest of LIBERO-Plus" in text
    assert "no row changed outside a logged action" in text
    assert "**OpenVLA**: p. 1: 1 on LIBERO-Long; unperturbed 50 (p1-v2)" in text
    assert "53.7 in arXiv 2502.19645 (p. 1), disputed by 50.0 in arXiv 2510.13626 (p. 1)" in text
    assert "| results | 1 | 0 | 0 |" in text and "| contested | 1 | 0 | 0 |" in text


def test_a_benchmark_named_as_the_presented_model_makes_no_model_row(project):
    ctx, pdf = project
    out = facts(pdf)
    out["presented_models"] = ["LIBERO"]  # a benchmark paper: "Ours" has no model to name
    done = ingest.ingest(ctx, pdf, ingest.make_agent(scripted(out)[0]), context=32768)
    assert ctx.lake.con.execute("SELECT count(*) FROM models WHERE title = 'LIBERO'").fetchone()[0] == 0
    assert any("94.5" in d or "no model" in d for d in done.dropped) or \
        ctx.lake.con.execute("SELECT count(*) FROM results WHERE value = 94.5").fetchone()[0] == 0
    assert done.checked.errors == []


def test_a_value_in_a_total_column_or_avg_row_is_sent_back_and_never_written(project):
    ctx, pdf = project
    later = second_paper(ctx, [("OpenVLA", "84.7", "50.0")])
    # add a Total column and an Avg row to the later paper's table
    page = FPDF(unit="pt", format="letter")
    page.set_font("Helvetica", size=9)
    page.add_page()
    page.text(54, 80, "Table 2: LIBERO results, rerun by us.")
    for n, row in enumerate([("Method", "Spatial", "Total"), ("OpenVLA", "84.7", "60.7"), ("Avg", "70.0", "55.0")]):
        for x, v in zip((54, 140, 200), row):
            page.text(x, 100 + 14 * n, v)
    page.output(str(later))
    with pdfplumber.open(later) as doc:
        _, cells = render_page(doc.pages[0], 1)
    v = {c.text: k.split(":")[1] for k, c in cells.items()}
    base = {"page": 1, "benchmark": "LIBERO", "model": "OpenVLA", "suite": "LIBERO-Spatial"}
    out = {"results": [{**base, "cell": v["60.7"], "value": "60.7"}, {**base, "cell": v["70.0"], "value": "70.0"},
                       {**base, "cell": v["84.7"], "value": "84.7"}]}
    model, seen = scripted(out)
    done = ingest.ingest(ctx, later, ingest.make_agent(model), context=32768)
    assert any("in the Total column" in str(s) for s in seen) and any("in the Avg row" in str(s) for s in seen)
    values = {r[0] for r in ctx.lake.con.execute("SELECT value FROM results WHERE iri LIKE '%2510.13626%'").fetchall()}
    assert values == {84.7}
    assert done.checked.errors == []


def test_numbers_off_a_figure_or_above_100_are_not_results():
    from kdbagent.layout import Cell
    from kdbagent.terms import Term, Terms

    terms = Terms({t.key: t for t in [
        Term("robotics/benchmarks/libero", "i:libero", "LIBERO"),
        Term("robotics/benchmarks/libero-spatial", "i:sp", "LIBERO-Spatial", ["Spatial"], ["robotics/benchmarks/libero"]),
        Term("robotics/tasks/manipulation", "i:m", "Robot manipulation"),
        Term("robotics/embodiments/franka-panda", "i:f", "Franka Emika Panda"),
    ]})
    r = ingest.Result(model="OpenVLA", page=4, cell="v1", value="97.1", benchmark="LIBERO", suite="Spatial")
    chart = ingest._result_row(r, Cell(4, "97.1", [0, 0, 1, 1]), terms, "Figure 1: LIBERO Spatial robustness.")
    assert "no table" in chart
    count = ingest._result_row(r.model_copy(update={"value": "376"}), Cell(4, "376", [0, 0, 1, 1]), terms,
                               "Table 7: LIBERO Spatial tasks.")
    assert "between 0 and 100" in count


def test_every_ask_request_fits_the_context_and_the_last_ones_ask_for_the_answer(project):
    from kdbagent import ask
    from kdb_tools import guard

    ctx, pdf = project
    ingest.ingest(ctx, pdf, ingest.make_agent(scripted(facts(pdf))[0]), context=32768)
    sizes, prompts = [], []

    def respond(messages, info):  # a model that keeps running big queries, each a little different
        sizes.append(ask._size(messages))
        prompts.extend(p.content for m in messages for p in m.parts if type(p).__name__ == "UserPromptPart")
        n = len(sizes)
        if n < 19:
            return ModelResponse(parts=[ToolCallPart("sql", {"query": f"SELECT *, {n} AS n FROM results, papers, "
                                                              "models, range(300)"})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": False, "note": "none"})])

    agent = ask.make_agent(FunctionModel(respond), context=16384)
    out = ask.run(agent, ctx, "What does RT-2 get on CALVIN?").output
    budget = int(16384 * guard.SHARE) - 3000
    assert out.answerable is False and max(sizes) <= budget
    assert ask.LAST_CALLS in prompts


def test_fit_drops_older_tool_results_first():
    from pydantic_ai.messages import ModelRequest, ToolReturnPart, UserPromptPart
    from kdbagent import ask

    big = {"rows": ["x" * 400] * 50}
    msgs = [ModelRequest(parts=[UserPromptPart("q")])]
    for i in range(6):
        msgs.append(ModelResponse(parts=[ToolCallPart("sql", {"query": str(i)}, tool_call_id=f"c{i}")]))
        msgs.append(ModelRequest(parts=[ToolReturnPart("sql", big, tool_call_id=f"c{i}")]))
    fitted, shrunk = ask.fit(msgs, 8000)
    assert shrunk and ask._size(fitted) <= 8000
    assert fitted[-1].parts[0].content == big  # the latest result is kept whole when the older ones make room
    assert fitted[2].parts[0].content == ask.DROPPED


def test_a_garbled_tool_call_is_sent_back_short_and_results_has_no_limit_to_garble(project):
    from kdbagent import ask

    ctx, _ = project
    seen = []

    def respond(messages, info):
        seen.append(ask._size(messages))
        if len(seen) == 1:  # Gemma once wrote a limit thousands of digits long
            return ModelResponse(parts=[ToolCallPart("results", '{"benchmark": null, "limit": 1' + "0" * 20000)])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable": False})])

    agent = ask.make_agent(FunctionModel(respond))
    ask.run(agent, ctx, "q")
    assert seen[1] < 2000  # the garbled call is cut in the history, and the retry prompt that quotes it too
    tool = next(ts.tools["results"] for ts in agent.toolsets if "results" in getattr(ts, "tools", {}))
    assert "limit" not in tool.function_schema.json_schema["properties"]
