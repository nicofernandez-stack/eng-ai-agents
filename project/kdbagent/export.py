"""kdb export, with the catalog read after the lake is closed.

kdb_tools.export.export reads catalog.ducklake while the lake still has it open. Linux and macOS allow that, but
Windows locks a file DuckDB has open, so the read fails with PermissionError [Errno 13]. This is the same export,
step for step, with that one read moved after lake.close(). The folder it writes, and its manifest.json, are the
same as okf-export's, so okf-restore checks and restores it the same way.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from kdb_tools.export import MANIFEST, ExportError, _read, _sha, data_files, snapshot_ids
from kdb_tools.lake import Lake, LakeConfig, store_for


def export(cfg: LakeConfig, bundle: Path, out: Path) -> Path:
    """Write out/<team>-<snapshot>/ at the latest snapshot and return it. The bundle is graded from git."""
    lake = Lake.open(cfg)
    try:
        snapshot = lake.snapshot()
        if snapshot not in snapshot_ids(lake):
            raise ExportError(f"snapshot {snapshot} does not exist")
        dest = Path(out) / f"{cfg.team}-{snapshot}"
        if dest.exists() and any(dest.iterdir()):
            raise ExportError(f"{dest} is not empty; export into a fresh folder")
        files: dict[str, bytes] = {}
        prefix = cfg.data_path.rstrip("/") + "/"
        for path in data_files(lake, snapshot):
            if not path.startswith(prefix):
                raise ExportError(f"data file {path} is outside the data path {cfg.data_path}")
            try:
                files["data/" + path[len(prefix):]] = _read(cfg, path)
            except OSError as e:
                raise ExportError(f"cannot read data file {path}: {e}")
        store = store_for(cfg)
        for sha, key in lake.con.execute(
                f"SELECT sha256, object_key FROM kdb.media AT (VERSION => {int(snapshot)})").fetchall():
            try:
                data = store.get(key)
            except Exception as e:
                raise ExportError(f"cannot read media object {key}: {e}")
            if _sha(data) != sha:
                raise ExportError(f"media object {key} does not match its sha256 {sha}")
            files["media/" + key.removeprefix("media/")] = data
        lake.con.execute("CHECKPOINT __ducklake_metadata_lake")  # fold the write-ahead log into the file we copy
    finally:
        lake.close()
    # Only now, with the lake closed, can Windows read the catalog file.
    files["catalog/" + Path(cfg.catalog).name] = Path(cfg.catalog).read_bytes()
    dest.mkdir(parents=True, exist_ok=True)
    for rel, data in files.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    manifest = {"team": cfg.team, "snapshot": snapshot, "iri_base": cfg.iri_base,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "files": {rel: _sha(data) for rel, data in sorted(files.items())}}
    (dest / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return dest
