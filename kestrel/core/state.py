"""The design state: one JSON file that holds every computed value.

Each entry stores value, unit, source module and iteration, so any number in a
report or in the CAD can be traced to the calculation that produced it.  M7
builds the CAD from this file only.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import paths


def _to_jsonable(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return [_to_jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, float) and (np.isnan(x) or np.isinf(x)):
        return None
    return x


@dataclass
class Entry:
    value: Any
    unit: str
    source: str
    iteration: int
    note: str = ""

    def as_dict(self) -> dict:
        d = {"value": _to_jsonable(self.value), "unit": self.unit, "source": self.source, "iteration": self.iteration}
        if self.note:
            d["note"] = self.note
        return d


@dataclass
class DesignState:
    values: dict[str, Entry] = field(default_factory=dict)
    iteration: int = 0
    history: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    # -- access -------------------------------------------------------------
    def set(self, key: str, value: Any, unit: str, source: str, note: str = "") -> None:
        self.values[key] = Entry(value=value, unit=unit, source=source, iteration=self.iteration, note=note)

    def get(self, key: str, default: Any = None) -> Any:
        e = self.values.get(key)
        return default if e is None else e.value

    def __getitem__(self, key: str) -> Any:
        if key not in self.values:
            raise KeyError(f"design_state has no {key!r} — run the module that computes it first")
        return self.values[key].value

    def __contains__(self, key: str) -> bool:
        return key in self.values

    def unit(self, key: str) -> str:
        return self.values[key].unit

    def source(self, key: str) -> str:
        return self.values[key].source

    def array(self, key: str) -> np.ndarray:
        return np.asarray(self[key], dtype=float)

    # -- persistence --------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "meta": {
                "project": "KESTREL-B",
                "iteration": self.iteration,
                "written": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                **_to_jsonable(self.meta),
            },
            "history": _to_jsonable(self.history),
            "values": {k: v.as_dict() for k, v in sorted(self.values.items())},
        }

    def save(self, path: Path | None = None) -> Path:
        path = Path(path or paths.DESIGN_STATE)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1, allow_nan=False)
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> "DesignState":
        path = Path(path or paths.DESIGN_STATE)
        if not path.exists():
            return cls()
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        st = cls(iteration=int(raw.get("meta", {}).get("iteration", 0)), history=raw.get("history", []))
        st.meta = {k: v for k, v in raw.get("meta", {}).items() if k not in ("project", "iteration", "written")}
        for k, v in raw.get("values", {}).items():
            st.values[k] = Entry(v["value"], v["unit"], v["source"], int(v["iteration"]), v.get("note", ""))
        return st

    def summary(self, keys: list[str] | None = None) -> str:
        keys = keys or sorted(self.values)
        lines = []
        for k in keys:
            if k not in self.values:
                continue
            e = self.values[k]
            v = e.value
            if isinstance(v, float):
                txt = f"{v:.6g}"
            elif isinstance(v, (int, str, bool)):
                txt = str(v)
            else:
                txt = f"<{type(v).__name__}>"
            lines.append(f"{k:28s} {txt:>14s} {e.unit:10s} [{e.source}, it {e.iteration}]")
        return "\n".join(lines)
