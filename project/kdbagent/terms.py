"""The ontology terms of the kDB, read from its Term pages, so the agent can name conditions by term."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Term:
    key: str  # <ontology>/<kind>/<slug>, such as robotics/benchmarks/libero-long
    iri: str
    label: str
    alt_labels: list[str] = field(default_factory=list)
    broader: list[str] = field(default_factory=list)  # keys of broader terms

    @property
    def ontology(self) -> str:
        return self.key.split("/")[0]

    @property
    def kind(self) -> str:
        return self.key.split("/")[1]

    @property
    def slug(self) -> str:
        return self.key.split("/")[-1]


def _frontmatter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    return yaml.safe_load(text[3:end]) or {} if end > 0 else {}


def load_terms(root: Path) -> dict[str, Term]:
    """Every Term page under ontology/, by key."""
    out: dict[str, Term] = {}
    base = root / "ontology"
    for path in sorted(base.glob("*/*/*.md")):
        fm = _frontmatter(path)
        if fm.get("type") != "Term" or not fm.get("iri"):
            continue
        key = path.relative_to(base).with_suffix("").as_posix()
        broader = [b.removeprefix("/ontology/").removesuffix(".md") for b in fm.get("broader") or []]
        out[key] = Term(key, fm["iri"], fm.get("pref_label") or fm.get("title") or key,
                        list(fm.get("alt_labels") or []), broader)
    return out


class Terms:
    """Lookups over the terms: by kind, by the slug the model gives, and up the broader links."""

    def __init__(self, terms: dict[str, Term]):
        self.all = terms

    def of_kind(self, kind: str, ontologies: tuple[str, ...] | None = None) -> list[Term]:
        return [t for t in self.all.values() if t.kind == kind and (ontologies is None or t.ontology in ontologies
                                                                    or any(o in t.ontology for o in ontologies))]

    def find(self, kind: str, name: str | None) -> Term | None:
        """The term of this kind that the model named, by key, slug, label or alt label."""
        if not name:
            return None
        want = _norm(name.split("/")[-1])
        for t in self.of_kind(kind):
            if want in {_norm(t.slug), _norm(t.label), *(_norm(a) for a in t.alt_labels)} or name == t.key:
                return t
        return None

    def ancestors(self, key: str) -> set[str]:
        seen, todo = set(), [key]
        while todo:
            k = todo.pop()
            for b in self.all.get(k, Term(k, "", "")).broader:
                if b not in seen:
                    seen.add(b)
                    todo.append(b)
        return seen

    def prompt(self) -> str:
        """The terms the model may use, grouped by kind, one line each."""
        lines = []
        for kind, title in (("benchmarks", "Benchmarks and suites"), ("tasks", "Tasks"),
                            ("embodiments", "Robots (embodiments)"), ("perturbations", "Perturbations"),
                            ("collection", "Dataset collection methods"), ("roles", "Training roles")):
            lines.append(f"{title}:")
            for t in sorted(self.of_kind(kind), key=lambda t: t.key):
                under = f"; under {', '.join(b.split('/')[-1] for b in t.broader)}" if t.broader else ""
                alts = f"; also written {', '.join(t.alt_labels[:4])}" if t.alt_labels else ""
                lines.append(f"  {t.slug} ({t.label}{alts}{under})")
        return "\n".join(lines)


def _norm(s: str) -> str:
    return "".join(c for c in s.lower() if c.isalnum())
