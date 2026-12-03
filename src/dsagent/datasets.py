"""Development datasets (task 9), downloaded from OpenML over HTTPS.

Each dataset lands in its own folder, because the sandbox mounts the CSV's parent
folder read-only: an agent working on one dataset can't see the others.

    data/<name>/<name>.csv
    data/<name>/meta.json   OpenML id + version, target, shape, sha256, source

Uses scikit-learn's fetch_openml (HTTPS to openml.org only; parsed with pandas).
The week 5-6 benchmark will extend DATASETS to 15-30 entries.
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
        "n_rows": int(len(df)), "n_cols": int(df.shape[1]),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    (out.parent / "meta.json").write_text(json.dumps(meta, indent=1))
    return out


def download_all(data_dir: Path = DATA_DIR, force: bool = False) -> dict[str, Path]:
    return {name: download(name, data_dir, force) for name in DATASETS}
