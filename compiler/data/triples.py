"""Training triple schema (DESIGN.md §7.1).

No manual annotation anywhere in this project — `accepted` is always a
naturally-occurring label (user-accepted output, human-agent transcript,
or a benchmark's reference answer standing in for it during early stages).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator


@dataclass
class RoutingObserved:
    corpora_hit: list[str] = field(default_factory=list)
    k_used: int = 0
    tool: str = ""
    retrieval_was_necessary: bool | None = None


@dataclass
class TripleMeta:
    timestamp: str | None = None
    edit_distance_from_model_output: int | None = None


@dataclass
class Triple:
    id: str
    query: str
    candidates: list[str]
    accepted: str
    source: str
    user_id: str | None = None
    role_id: str | None = None
    routing_observed: RoutingObserved = field(default_factory=RoutingObserved)
    meta: TripleMeta = field(default_factory=TripleMeta)

    def validate(self) -> None:
        if not self.id:
            raise ValueError("Triple.id must be non-empty")
        if not self.query:
            raise ValueError(f"Triple {self.id}: query must be non-empty")
        if not self.accepted:
            raise ValueError(f"Triple {self.id}: accepted must be non-empty")
        if not isinstance(self.candidates, list):
            raise ValueError(f"Triple {self.id}: candidates must be a list")
        if not self.source:
            raise ValueError(f"Triple {self.id}: source must be non-empty")
        if self.routing_observed.k_used < 0:
            raise ValueError(f"Triple {self.id}: k_used must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Triple":
        routing = RoutingObserved(**d.get("routing_observed", {}))
        meta = TripleMeta(**d.get("meta", {}))
        return cls(
            id=d["id"],
            query=d["query"],
            candidates=list(d.get("candidates", [])),
            accepted=d["accepted"],
            source=d["source"],
            user_id=d.get("user_id"),
            role_id=d.get("role_id"),
            routing_observed=routing,
            meta=meta,
        )


def write_jsonl(triples: list[Triple], path: str) -> None:
    with open(path, "w") as f:
        for t in triples:
            t.validate()
            f.write(json.dumps(t.to_dict()) + "\n")


def read_jsonl(path: str) -> Iterator[Triple]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            t = Triple.from_dict(json.loads(line))
            t.validate()
            yield t
