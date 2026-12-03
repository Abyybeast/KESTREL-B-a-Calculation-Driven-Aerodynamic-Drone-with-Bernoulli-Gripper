"""Loading of configuration files and the parts catalog."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

from . import paths
from .schema import Materials, Requirements


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=4)
def load_requirements(path: str | None = None) -> Requirements:
    return Requirements.model_validate(load_yaml(Path(path) if path else paths.CONFIG / "requirements.yaml"))


@lru_cache(maxsize=4)
def load_materials(path: str | None = None) -> Materials:
    return Materials.model_validate(load_yaml(Path(path) if path else paths.CONFIG / "materials.yaml"))


CATALOG_FILES = ("motors", "props", "batteries", "blowers", "tubes", "rods", "avionics", "electronics")


def load_catalog(name: str, directory: Path | None = None) -> pd.DataFrame:
    """Load one catalog CSV.  Rows without a source link are kept but flagged."""
    if name not in CATALOG_FILES:
        raise KeyError(f"unknown catalog {name!r}; expected one of {CATALOG_FILES}")
    path = (directory or paths.CATALOG) / f"{name}.csv"
    df = pd.read_csv(path, comment="#", skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    if "id" not in df.columns:
        raise ValueError(f"{path}: missing 'id' column")
    if df["id"].duplicated().any():
        raise ValueError(f"{path}: duplicate ids {df['id'][df['id'].duplicated()].tolist()}")
    if "source_url" in df.columns:
        df["has_source"] = df["source_url"].fillna("").astype(str).str.startswith("http")
    else:
        df["has_source"] = False
    return df


def parse_curve(text) -> list[float]:
    """Parse a semicolon-separated list such as ``0;0.002;0.004``."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return []
    return [float(x) for x in str(text).replace(",", ";").split(";") if str(x).strip()]
