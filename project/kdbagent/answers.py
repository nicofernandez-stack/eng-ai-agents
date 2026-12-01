"""What happens to an answer after the ask agent gives it: the history, --show and --save.

history.sqlite, next to kdb.toml, keeps every question with its answer, its citations, the model, the token
counts, the git commit of the kDB and the snapshot of the lake at the time, and the full conversation. The commit
and the snapshot record which version of the kDB an answer used, so when a later ingest changes a row you can see
which earlier answers relied on the old version.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
import subprocess
from pathlib import Path

from kdb_tools.actions import Context, Failed
from kdb_tools.actions.objects import DeleteObjects, UpsertObjects
from kdb_tools.tools import KdbTools

from .ask import Answer, Citation

ANALYSIS = "https://kdb.aegean.ai/vla/classes/analysis"

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
  id INTEGER PRIMARY KEY,
  asked_at TEXT NOT NULL,
  question TEXT NOT NULL,
  answerable INTEGER NOT NULL,
  answer TEXT NOT NULL,          -- the answer as printed
  claims TEXT NOT NULL,          -- JSON: the claims, each with its row and evidence indexes
  citations TEXT NOT NULL,       -- JSON: every citation, with paper, page, bbox and quote or value
  papers TEXT NOT NULL,          -- the arXiv ids the answer cites, space separated, for history --paper
  model TEXT,
  input_tokens INTEGER,
  output_tokens INTEGER,
  requests INTEGER,
  kdb_commit TEXT,               -- git commit of the kDB, with +changes when it had uncommitted changes
  lake_snapshot INTEGER,
  conversation TEXT,             -- JSON: every message of the run
  saved_iri TEXT                 -- the analyses row, when the answer was saved with --save
)
"""


def _db(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.execute(SCHEMA)
    return con


def kdb_commit(root: Path) -> str:
    """The git commit the kDB is at, marked when the kDB has changes that are not committed."""
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "."], capture_output=True,
                               text=True).stdout.strip()
        return head + ("+changes" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "not a git repository"


def record(path: Path, ctx: Context, question: str, answer: Answer, cites: list[Citation], printed: str,
           model: str, usage, messages_json: bytes | str, saved_iri: str | None = None) -> int:
    con = _db(path)
    with con:
        cur = con.execute(
            "INSERT INTO questions (asked_at, question, answerable, answer, claims, citations, papers, model, "
            "input_tokens, output_tokens, requests, kdb_commit, lake_snapshot, conversation, saved_iri) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (dt.datetime.now().isoformat(timespec="seconds"), question, int(answer.answerable), printed,
             answer.model_dump_json(), json.dumps([c.model_dump() for c in cites]),
             " " + " ".join(sorted({c.paper for c in cites})) + " ", model,
             getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None),
             getattr(usage, "requests", None), kdb_commit(ctx.root), ctx.lake.snapshot(),
             messages_json.decode() if isinstance(messages_json, bytes) else messages_json, saved_iri))
    con.close()
    return cur.lastrowid


def mark_saved(path: Path, qid: int, iri: str):
    con = _db(path)
    with con:
        con.execute("UPDATE questions SET saved_iri = ? WHERE id = ?", (iri, qid))
    con.close()


def history(path: Path, paper: str | None = None) -> str:
    if not path.exists():
        return "no questions asked yet"
    con = _db(path)
    sql = "SELECT id, asked_at, question, answer, model, input_tokens, output_tokens, kdb_commit, lake_snapshot, " \
          "saved_iri FROM questions"
    rows = con.execute(sql + (" WHERE papers LIKE ? ORDER BY id" if paper else " ORDER BY id"),
                       ([f"% {paper} %"] if paper else [])).fetchall()
    con.close()
    if not rows:
        return f"no answers cite {paper}" if paper else "no questions asked yet"
    out = []
    for qid, at, q, a, model, tin, tout, commit, snap, saved in rows:
        out.append(f"#{qid}  {at}  {q}")
        out.append("    " + a.replace("\n", "\n    "))
        meta = f"    model {model}, {tin or 0} tokens in, {tout or 0} out, kDB {str(commit)[:12]}, lake snapshot {snap}"
        out.append(meta + (f", saved as {saved}" if saved else ""))
        out.append("")
    return "\n".join(out).rstrip()


# --- --show: the cited regions, highlighted ---

def show(ctx: Context, cites: list[Citation], out: Path, scale: float = 2.0) -> Path | None:
    """One PNG with every cited region, cut from the annotated copy of its paper, the cited box outlined in red."""
    import pypdfium2 as pdfium
    from PIL import Image, ImageDraw

    seen, crops = set(), []
    for c in cites:
        key = (c.paper, c.page, tuple(c.bbox))
        if key in seen:
            continue
        seen.add(key)
        pdf = ctx.root / "annotated" / f"{c.paper}.pdf"
        if not pdf.exists():
            pdf = ctx.root / "papers" / f"{c.paper}.pdf"
        if not pdf.exists():
            continue
        doc = pdfium.PdfDocument(str(pdf))
        page = doc[c.page - 1]
        width, height = page.get_size()
        image = page.render(scale=scale, may_draw_forms=True, draw_annots=True).to_pil().convert("RGB")
        doc.close()
        x0, y0, x1, y1 = c.bbox
        box = [x0 * scale, (height - y1) * scale, x1 * scale, (height - y0) * scale]
        ImageDraw.Draw(image).rectangle([box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3], outline=(220, 0, 0), width=3)
        if c.value is not None:  # a table value: the whole width, so its row label and column header show
            left, right = 0, image.width
        else:
            left, right = max(0, box[0] - 60), min(image.width, box[2] + 60)
        top, bottom = max(0, box[1] - 90), min(image.height, box[3] + 90)
        crop = image.crop((int(left), int(top), int(right), int(bottom)))
        crops.append((f"[{len(crops) + 1}] arXiv {c.paper}, page {c.page}", crop))
    if not crops:
        return None
    pad, caption = 12, 24
    width = max(c.width for _, c in crops) + 2 * pad
    height = sum(c.height + caption + pad for _, c in crops) + pad
    sheet = Image.new("RGB", (int(width), int(height)), "white")
    draw = ImageDraw.Draw(sheet)
    y = pad
    for label, crop in crops:
        draw.text((pad, y + 4), label, fill=(0, 0, 0))
        sheet.paste(crop, (pad, y + caption))
        y += crop.height + caption + pad
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


# --- --save: the answer as an analyses row ---

def save(ctx: Context, question: str, answer: Answer, cites: list[Citation]) -> tuple[str | None, list[str]]:
    """File the answer as an analyses row. It must pass okf-validate and okf-ground, or nothing is saved.
    Returns the row's iri, or None with the reasons it was not saved."""
    if not answer.answerable or not cites:
        return None, ["there is no answer to save"]
    slug = "-".join(w for w in "".join(c if c.isalnum() else " " for c in question.lower()).split())[:60]
    iri = f"{ctx.iri_base}analyses/{slug}-{hashlib.sha1(question.encode()).hexdigest()[:8]}"
    evidence, seen = [], set()
    for c in cites:
        key = (c.sha256, c.page, tuple(c.bbox), c.quote, c.value)
        if key not in seen:
            seen.add(key)
            ref = {"sha256": c.sha256, "page": c.page, "bbox": c.bbox}
            ref.update({"quote": c.quote} if c.quote else {"value": c.value})
            evidence.append(ref)
    row = {"iri": iri, "title": question[:200], "question": question,
           "answer": " ".join(c.text for c in answer.claims),
           "drew_on": list(dict.fromkeys(c.object for c in answer.claims)), "evidence": evidence}
    params = {"class_iri": ANALYSIS, "rows": [row]}
    try:
        UpsertObjects().submit(ctx, params, UpsertObjects().dry_run(ctx, params))
    except Failed as e:
        return None, list(e.messages)
    checked = KdbTools(ctx.root, ctx=ctx).check_pages([f"analyses/{iri}"])
    errors = [str(f) for f in checked.errors]
    if errors:
        undo = {"class_iri": ANALYSIS, "iris": [iri], "reason": "the saved answer did not pass okf-validate and okf-ground"}
        DeleteObjects().submit(ctx, undo, DeleteObjects().dry_run(ctx, undo))
        return None, errors
    return iri, []
