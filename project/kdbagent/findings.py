"""kdb findings <snapshot>: a draft of the findings report for an ingest, from the lake's own record.

It compares the lake at the given snapshot (the one Submission 1 exported) with the lake now, using the same
lake_diff that okf-diff runs, so the rows it lists are the rows the graders' diff will list, each with the actions
that changed it. It reads the kDB's changed files from git. The draft groups the rows so that it fits in two
pages: results by model, one line per model with every value; then the other tables; then every contested row
with both sources. Edit the wording before you submit it.
"""

from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from pathlib import Path

from kdb_tools import diff as D
from kdb_tools.lake import Lake, LakeConfig

from .terms import Terms, load_terms


def _rows_at(lake: Lake, table: str, snapshot: int) -> dict[str, dict]:
    try:
        cur = lake.con.execute(f'SELECT * FROM "{table}" AT (VERSION => {int(snapshot)})')
    except Exception:
        return {}
    names = [d[0] for d in cur.description]
    key = "sha256" if "sha256" in names and "iri" not in names else "iri"
    return {r[names.index(key)]: dict(zip(names, r)) for r in cur.fetchall()}


def _evidence(row: dict) -> list[dict]:
    ev = row.get("evidence") or []
    return json.loads(ev) if isinstance(ev, str) else ev


def _paper(iri: str) -> str:
    return iri.split("/results/")[-1].split("/")[0] if "/results/" in iri else ""


def draft(cfg: LakeConfig, bundle: Path, since: int, paper: str | None = None) -> str:
    report = D.lake_diff(cfg, bundle, since, _latest(cfg))
    a, b = report.extra["snapshots"]
    tables = report.extra["tables"]
    terms = Terms(load_terms(bundle))
    label = {t.iri: t.label for t in terms.all.values()}

    lake = Lake.open(cfg)
    try:
        old = {t: _rows_at(lake, t, a) for t in ("models", "datasets", "results", "trained_on", "contested", "papers")}
        new = {t: _rows_at(lake, t, b) for t in old}
        media_new = lake.con.execute(f"SELECT sha256, object_key FROM kdb.media AT (VERSION => {int(b)})").fetchall()
    finally:
        lake.close()
    models = {**{k: v["title"] for k, v in old["models"].items()}, **{k: v["title"] for k, v in new["models"].items()}}
    datasets = {**{k: v["title"] for k, v in old["datasets"].items()},
                **{k: v["title"] for k, v in new["datasets"].items()}}
    papers = {v["media"]: v for v in new["papers"].values()}
    by_iri = {**old["results"], **new["results"]}
    unlogged = [f for f in report.findings if f.rule == "diff.unlogged"]

    def n(table: str, kind: str) -> list[str]:
        return [x["iri"] for x in tables.get(table, {}).get(kind, [])]

    out = [f"# Findings: ingest of {paper or 'the new paper'}", "",
           f"The lake went from snapshot {a} (Submission 1) to snapshot {b}, through "
           f"{len(report.extra['actions'])} logged actions. Every row below was written by one of them"
           + (" and no row changed outside a logged action." if not unlogged else
              f"; {len(unlogged)} changes were NOT logged: see the end."), ""]

    # Pages and files
    out += ["## Pages and files that changed", ""]
    changed_files = _git_changes(bundle)
    pages = [f for f in changed_files if f[1].endswith(".md")]
    out.append("No page changed: the paper added no term or type, so every page is byte-identical."
               if not pages else "Pages: " + "; ".join(f"{s} {p}" for s, p in pages) + ".")
    others = [p for s, p in changed_files if not p.endswith(".md")]
    if others:
        out.append("Files: " + ", ".join(others) + " (the highlighted copy, registered again with RegisterMedia).")
    added_media = n("kdb.media", "added")
    if added_media:
        out.append(f"Media registered: {len(added_media)} file(s), the paper's PDF and each version of its highlighted "
                   "copy (RegisterMedia, so every row's evidence names a registered file).")
    out.append("")

    # Rows
    out += ["## Rows that changed, and why", ""]
    counts = {t: {k: len(n(t, k)) for k in ("added", "changed", "removed")} for t in old}
    out.append("| Table | Added | Changed | Removed |")
    out.append("|---|---|---|---|")
    for t, c in counts.items():
        if any(c.values()):
            out.append(f"| {t} | {c['added']} | {c['changed']} | {c['removed']} |")
    out.append("")

    added_results = [new["results"][i] for i in n("results", "added")]
    if added_results:
        out.append(f"**Results added ({len(added_results)}).** Every one is a number the new paper reports, with its "
                   "table cell as evidence and its conditions as terms. Grouped by model and page; row ids are "
                   f"{paper_id(added_results)}/p<page>-v<n>:")
        out.append("")
        groups: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
        for r in added_results:
            page = (_evidence(r) or [{}])[0].get("page", 0)
            groups[models.get(r["model"], r["model"])][page].append(r)
        for model in sorted(groups):
            parts = []
            for page, rs in sorted(groups[model].items()):
                suites = sorted({label.get(r["suite"], "") for r in rs})
                perts = {label.get(r.get("perturbation") or "", "") for r in rs}
                clean = [r for r in rs if not r.get("perturbation")]
                what = f"{len(rs)} on {', '.join(suites)}"
                if perts - {""}:
                    what += f" under {len(perts - {''})} perturbations"
                if clean:
                    what += "; unperturbed " + ", ".join(f"{r['value']:g}" for r in clean)
                parts.append(f"p. {page}: {what} ({_ranges(rs)})")
            out.append(f"- **{model}**: " + "; ".join(parts))
        out.append("")
    for table, title, name in (("models", "Models", lambda r: r["title"]),
                               ("datasets", "Datasets", lambda r: r["title"]),
                               ("trained_on", "Training links",
                                lambda r: f"{models.get(r['model'], r['model'])} trained on "
                                          f"{datasets.get(r['dataset'], r['dataset'])} ({label.get(r['role'], '')})"),
                               ("papers", "Papers", lambda r: f"{r['title']} (arXiv {r['arxiv_id']})")):
        added = [new[table][i] for i in n(table, "added")]
        if added:
            why = {"models": "a model the paper evaluates that the kDB did not have yet",
                   "datasets": "a dataset the paper describes", "trained_on": "a sentence of the paper says so",
                   "papers": "the paper itself"}[table]
            out.append(f"**{title} added ({len(added)})**, each {why}: " + "; ".join(name(r) for r in added) + ".")
            out.append("")
        changed = n(table, "changed")
        if changed:
            lines = []
            for i in changed:
                cols = [c for c in new[table][i] if old[table][i].get(c) != new[table][i].get(c)]
                desc = ", ".join(f"{c}: {_short(old[table][i].get(c))} → {_short(new[table][i].get(c))}" for c in cols)
                lines.append(f"{name(new[table][i])} ({desc})")
            out.append(f"**{title} changed ({len(changed)})**: " + "; ".join(lines) + ".")
            out.append("")
        removed = n(table, "removed")
        if removed:
            out.append(f"**{title} removed ({len(removed)})**: " + "; ".join(name(old[table][i]) for i in removed) + ".")
            out.append("")

    # Contested
    contested = [new["contested"][i] for i in n("contested", "added") + n("contested", "changed")]
    out += ["## Claims the new paper contradicts or supersedes", ""]
    if not contested:
        out.append("No result of the new paper disagrees with an earlier paper's result under the same model, benchmark, "
                   "suite, task, robot, perturbation and metric, so no contested row was written. Its perturbed results "
                   "are new conditions, recorded as rows of their own, and do not overwrite or contest the clean ones.")
    for c in contested:
        claim_iri = c["claim"].split("#")[0]
        claim = by_iri.get(claim_iri, {})
        disputing = [by_iri.get(d.split("#")[0], {}) for d in c["disputed_by"] or []]
        out.append(f"- **{models.get(claim.get('model'), '?')}**, {claim.get('title', '')}: "
                   f"{claim.get('value')} in arXiv {_paper(claim_iri)} (p. {(_evidence(claim) or [{}])[0].get('page', '?')}), "
                   "disputed by " + ", ".join(
                       f"{d.get('value')} in arXiv {_paper(d.get('iri', ''))} (p. {(_evidence(d) or [{}])[0].get('page', '?')})"
                       for d in disputing)
                   + f". Contested row: {c['iri'].rsplit('/', 1)[-1]}. Both results are kept.")
    out.append("")
    out += ["## Contested rows written", ""]
    out.append(f"{len(contested)} contested row(s), listed above, each naming the older statement as claim and the "
               "newer as disputed_by, as <row IRI>#evidence/0." if contested else "None.")
    if unlogged:
        out += ["", "## Changes not made by a logged action", ""] + [f"- {f.path}: {f.message}" for f in unlogged]
    return "\n".join(out) + "\n"


def paper_id(rows: list[dict]) -> str:
    return _paper(rows[0]["iri"]) if rows else ""


def _ranges(rows: list[dict]) -> str:
    """Row ids as ranges: p31-v1–7, v9–15."""
    ids: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        tail = r["iri"].rsplit("/", 1)[-1]
        page, _, v = tail.partition("-v")
        if v.isdigit():
            ids[page].append(int(v))
    out = []
    for page, nums in sorted(ids.items()):
        nums.sort()
        spans, start = [], nums[0]
        for a, b in zip(nums, nums[1:] + [None]):
            if b != a + 1:
                spans.append(f"v{start}" if start == a else f"v{start}–{a}")
                start = b
        out.append(f"{page}-" + ", ".join(spans))
    return "; ".join(out)


def _short(v) -> str:
    s = json.dumps(v, ensure_ascii=False, default=str) if not isinstance(v, str) else v
    return s if len(s) <= 60 else s[:57] + "..."


def _latest(cfg: LakeConfig) -> int:
    lake = Lake.open(cfg)
    try:
        return lake.snapshot()
    finally:
        lake.close()


def _git_changes(bundle: Path) -> list[tuple[str, str]]:
    """The kDB's files that differ from the submission-1 tag, committed or not, as (status, path)."""
    try:
        out = subprocess.run(["git", "-C", str(bundle), "diff", "--name-status", "submission-1", "--", "."],
                             capture_output=True, text=True, check=True).stdout
        new = subprocess.run(["git", "-C", str(bundle), "ls-files", "--others", "--exclude-standard", "--", "."],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    rows = [tuple(line.split("\t", 1)) for line in out.splitlines() if "\t" in line]
    rows += [("A", p) for p in new.splitlines() if p]
    return [(s, p) for s, p in rows]
