"""The kdb command: lake init, ingest, ask, export and history.

kdb finds kdb.toml in the current folder or the nearest folder above it, and the kDB in the kdb
folder next to it, so you can run it from anywhere inside your project.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb
from kdb_tools import config, guard
from kdb_tools.actions import Failed
from kdb_tools.export import ExportError
from pydantic_ai.exceptions import AgentRunError, UsageLimitExceeded

from . import answers, ask, ingest
from .export import export
from . import lake as KL


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="kdb")
    p.add_argument("--config", type=Path, help="kdb.toml; default: the nearest one in or above this folder")
    p.add_argument("--kdb", type=Path, help="the kDB bundle; default: the kdb folder next to kdb.toml")
    sub = p.add_subparsers(dest="cmd", required=True)
    lake = sub.add_parser("lake", help="set up your lake").add_subparsers(dest="lake_cmd", required=True)
    init = lake.add_parser("init", help="make the lake, seed the ontologies and bind the tables")
    init.add_argument("--team", required=True, help="your team or student id, such as team-7; it goes into every IRI")
    i = sub.add_parser("ingest", help="add one paper to the lake")
    i.add_argument("pdf", type=Path)
    i.add_argument("--origin", help="where the PDF came from; default: its arXiv page")
    a = sub.add_parser("ask", help="answer a question from the lake")
    a.add_argument("question")
    a.add_argument("--show", action="store_true", help="show each cited region with its highlight")
    a.add_argument("--save", action="store_true", help="file the answer back into the lake as an Analysis row")
    a.add_argument("--verbose", "-v", action="store_true", help="print each request to the model and each tool call")
    e = sub.add_parser("export", help="write the lake into a folder to submit, such as your shared Drive folder")
    e.add_argument("out", type=Path)
    h = sub.add_parser("history", help="list earlier questions, answers and citations")
    h.add_argument("--paper", help="only answers that cite this paper, by arXiv id")
    sub.add_parser("fix-titles", help="give every library paper in the lake its listed title")
    sub.add_parser("merge-variants", help='fold models such as "OpenVLA fine-tuned" into the model they name')
    f = sub.add_parser("findings", help="draft the findings report: what changed since a snapshot, and why")
    f.add_argument("snapshot", type=int, help="the lake snapshot before the ingest, such as Submission 1's")
    f.add_argument("--paper", default="LIBERO-Plus (arXiv 2510.13626)")
    f.add_argument("--out", type=Path, default=Path("findings.md"))
    sub.add_parser("find-contested", help="write a contested row wherever papers report different numbers for "
                                          "one model under the same conditions")
    args = p.parse_args(argv)
    toml = args.config or KL.find_config()
    root = args.kdb or toml.absolute().parent / "kdb"
    name = "lake init" if args.cmd == "lake" else args.cmd
    try:
        if args.cmd == "history":
            print(answers.history(toml.absolute().parent / "history.sqlite", args.paper))
            return 0
        if args.cmd == "lake":
            for line in KL.init(toml, root, args.team):
                print(line)
            print(f"the lake of {args.team} is ready")
        elif args.cmd == "export":
            print(f"exported to {export(KL.lake_config(toml), root, args.out)}")
        elif args.cmd == "ingest":
            return _ingest(toml, root, args)
        elif args.cmd == "findings":
            from .findings import draft
            text = draft(KL.lake_config(toml), root, args.snapshot, args.paper)
            args.out.write_text(text, encoding="utf-8")
            print(f"wrote {args.out} ({len(text.split())} words); edit it into your report")
        elif args.cmd == "find-contested":
            ctx = KL.open_context(toml, root)
            try:
                rows, lines = ingest.find_contested(ctx)
            finally:
                ctx.lake.close()
            print("\n".join(lines) if lines else "no new contested claims")
            print(f"{len(rows)} contested rows written")
        elif args.cmd == "merge-variants":
            ctx = KL.open_context(toml, root)
            try:
                changed = ingest.merge_variants(ctx)
            finally:
                ctx.lake.close()
            print("\n".join(changed) if changed else "no model rows to fold")
        elif args.cmd == "fix-titles":
            ctx = KL.open_context(toml, root)
            try:
                changed = ingest.fix_paper_titles(ctx)
            finally:
                ctx.lake.close()
            print("\n".join(changed) if changed else "every paper already has its listed title")
        else:
            return _ask(toml, root, args)
    except NotImplementedError as e:
        print(f"kdb {name}: not written yet: {e}", file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        if Path(e.filename or "") != toml:
            raise
        print(f"kdb {name}: there is no {toml}; copy kdb.toml.example to kdb.toml", file=sys.stderr)
        return 1
    except UsageLimitExceeded:
        print(f"kdb {name}: the model looked things up {ask.REQUEST_LIMIT} times without giving an answer; "
              "nothing was recorded. Ask again, more narrowly.", file=sys.stderr)
        return 1
    except AgentRunError as e:  # the model gave up, ran out of retries or hit a usage limit
        print(f"kdb {name}: the model run failed: {e}", file=sys.stderr)
        return 1
    except (KL.LakeError, ExportError, Failed, config.ConfigError, guard.PromptTooLong, duckdb.Error,
            ingest.ServerRefused, ingest.NothingRead, ingest.DailyLimit) as e:
        print(f"kdb {name}: {e}", file=sys.stderr)
        return 1
    return 0


def _ingest(toml: Path, root: Path, args) -> int:
    cfg = config.load(toml)
    agent = ingest.make_agent(config.model_from(cfg), root, config.settings_from(cfg))
    ctx = KL.open_context(toml, root, model=cfg.model)
    try:
        done = ingest.ingest(ctx, args.pdf, agent, cfg.context, origin=args.origin)
    finally:
        ctx.lake.close()
    print(f"{len(done.facts)} facts, {len(done.rows)} rows written, {len(done.dropped)} facts left out")
    tables: dict[str, int] = {}
    for r in done.rows:
        tables[r.split("/", 1)[0]] = tables.get(r.split("/", 1)[0], 0) + 1
    print("  " + ", ".join(f"{n} {t}" for t, n in sorted(tables.items())))
    for reason in done.dropped[:15]:
        print(f"  left out: {reason}")
    if len(done.dropped) > 15:
        print(f"  ... and {len(done.dropped) - 15} more left out")
    for problem in done.checked.errors + done.checked.warnings:
        print(f"{problem.level} {problem.rule} {problem.path}: {problem.message}")
    return 1 if done.checked.errors else 0


def _ask(toml: Path, root: Path, args) -> int:
    cfg = config.load(toml)
    guard.check(ask.INSTRUCTIONS + args.question, cfg.context)
    ctx = KL.open_context(toml, root, model=cfg.model)
    project = toml.absolute().parent
    try:
        agent = ask.make_agent(config.model_from(cfg), config.settings_from(cfg), verbose=args.verbose,
                               context=cfg.context)
        run = ask.run(agent, ctx, args.question)
        out = run.output
        cites = ask.citations(ctx, out)
        printed = ask.render(out, cites)
        print(printed)
        usage = run.usage() if callable(run.usage) else run.usage
        qid = answers.record(project / "history.sqlite", ctx, args.question, out, cites, printed, cfg.model, usage,
                             run.all_messages_json())
        if args.show and cites:
            png = answers.show(ctx, cites, project / "answers" / f"question-{qid}.png")
            if png:
                print(f"\ncited regions: {png}")
                _open(png)
        if args.save:
            iri, problems = answers.save(ctx, args.question, out, cites)
            if iri:
                answers.mark_saved(project / "history.sqlite", qid, iri)
                print(f"\nsaved as {iri}; it passes okf-validate and okf-ground")
            else:
                print("\nnot saved: " + "; ".join(problems), file=sys.stderr)
                return 1
    finally:
        ctx.lake.close()
    return 0


def _open(path: Path):
    """Open the picture in the system's viewer, where there is one."""
    import os
    import subprocess
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
    except OSError:
        pass


if __name__ == "__main__":
    raise SystemExit(main())
