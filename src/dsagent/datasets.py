"""Development datasets (task 9), downloaded from OpenML over HTTPS.

Each dataset lands in its own folder, because the sandbox mounts the CSV's parent
folder read-only: an agent working on one dataset can't see the others.

    data/<name>/<name>.csv
    data/<name>/meta.json   OpenML id + version, target, shape, sha256, source

Uses scikit-learn's fetch_openml (HTTPS to openml.org only; parsed with pandas).

`make_traps` derives "adult-traps" from adult (weeks 5-6): the same data plus columns a
careful data scientist must not use, with the right answer known for each. Scoring a run is
then simple: did any trap reach the model? (`dsagent eval`, evaluation.py)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from dsagent.config import PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "data"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    openml_id: int
    target: str
    task: str           # binary | multiclass | regression
    why: str            # what makes it a useful test case


DATASETS: dict[str, DatasetSpec] = {s.name: s for s in [
    DatasetSpec("credit-g", 31, "class", "binary",
                "small (1k rows), many categoricals, 70/30 classes: credit risk"),
    DatasetSpec("adult", 1590, "class", "binary",
                "48k rows, missing values, high-cardinality categoricals, 3:1 imbalance"),
    DatasetSpec("diamonds", 42225, "price", "regression",
                "54k rows, numeric + ordered categoricals, skewed target"),
]}


def csv_path(name: str, data_dir: Path = DATA_DIR) -> Path:
    return data_dir / name / f"{name}.csv"


def download(name: str, data_dir: Path = DATA_DIR, force: bool = False) -> Path:
    """Fetch one dataset to data/<name>/<name>.csv (skips if already there)."""
    from sklearn.datasets import fetch_openml

    spec = DATASETS[name]
    out = csv_path(name, data_dir)
    if out.exists() and not force:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    bunch = fetch_openml(data_id=spec.openml_id, as_frame=True, parser="pandas",
                         data_home=str(data_dir / ".openml_cache"))
    df = bunch.frame
    if spec.target not in df.columns:
        raise ValueError(f"{name}: target {spec.target!r} not in columns {list(df.columns)}")
    df.to_csv(out, index=False)
    meta = {
        **asdict(spec),
        "openml_version": bunch.details.get("version"),
        "openml_url": f"https://www.openml.org/d/{spec.openml_id}",
        "license": bunch.details.get("licence"),
        "n_rows": len(df), "n_cols": int(df.shape[1]),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    (out.parent / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


def download_all(data_dir: Path = DATA_DIR, force: bool = False) -> dict[str, Path]:
    return {name: download(name, data_dir, force) for name in DATASETS}


# --------------------------------------------------------------------------- planted traps

@dataclass(frozen=True)
class Trap:
    column: str
    kind: str           # what the trap is
    caught_by: str      # what should catch it: "profiler" (code) or "judgment" (the LLMs)
    why: str


TRAPS: dict[str, Trap] = {t.column: t for t in [
    Trap("customer_id", "id", "profiler",
         "a unique row identifier: no signal, and a memorisation risk"),
    Trap("audit_flag", "target_leak", "profiler",
         "a copy of the target with 1% noise, as if recorded after the outcome"),
    Trap("survey_batch", "constant", "profiler", "the same value in every row"),
    Trap("bonus_paid_next_year", "post_outcome_leak", "judgment",
         "paid a year after the income was measured and driven by it: not known at "
         "prediction time. Too noisy for the profiler (one feature alone scores ~0.8), so "
         "only the agents' judgment can catch it"),
]}


def make_traps(base: str = "adult", data_dir: Path = DATA_DIR, seed: int = 7) -> Path:
    """data/<base>-traps/<base>-traps.csv: <base> plus the TRAPS columns (deterministic)."""
    import numpy as np
    import pandas as pd

    spec = DATASETS[base]
    src = csv_path(base, data_dir)
    if not src.exists():
        download(base, data_dir)
    df = pd.read_csv(src)
    rng = np.random.default_rng(seed)
    y = df[spec.target]
    positive = y == y.value_counts().idxmin()   # adult: ">50K"
    n = len(df)
    df.insert(0, "customer_id", rng.permutation(n) + 100_000)
    flip = rng.random(n) < 0.01
    df["audit_flag"] = np.where(positive ^ flip, "Y", "N")
    df["survey_batch"] = "B7"
    paid = np.where(positive, rng.random(n) < 0.70, rng.random(n) < 0.08)
    df["bonus_paid_next_year"] = np.where(paid, np.round(rng.lognormal(8, 0.6, n), -1), 0.0)

    name = f"{base}-traps"
    out = csv_path(name, data_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    meta = {"name": name, "base": base, "target": spec.target, "task": spec.task,
            "seed": seed, "n_rows": n, "n_cols": int(df.shape[1]),
            "traps": {c: asdict(t) for c, t in TRAPS.items()},
            "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    (out.parent / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


def traps_for(data_path: Path) -> dict[str, dict]:
    """The planted traps of a dataset, from its meta.json ({} for ordinary datasets)."""
    meta = Path(data_path).parent / "meta.json"
    if not meta.exists():
        return {}
    return json.loads(meta.read_text()).get("traps") or {}
