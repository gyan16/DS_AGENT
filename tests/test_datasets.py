"""Dataset download (task 9). Offline tests fake OpenML; one live test runs if openml.org is reachable."""

import json
import urllib.request
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from dsagent import cli
from dsagent import datasets as ds


def _fake_fetch(calls):
    def fetch_openml(data_id, **kwargs):
        calls.append(data_id)
        spec = next(s for s in ds.DATASETS.values() if s.openml_id == data_id)
        frame = pd.DataFrame({"a": [1, 2, 3], spec.target: [0, 1, 0]})
        return SimpleNamespace(frame=frame, details={"version": "1", "licence": "Public"})
    return fetch_openml


def test_registry_is_consistent():
    assert {"credit-g", "adult", "diamonds"} <= set(ds.DATASETS)
    for spec in ds.DATASETS.values():
        assert spec.task in {"binary", "multiclass", "regression"} and spec.openml_id > 0


def test_download_writes_csv_and_meta_and_caches(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("sklearn.datasets.fetch_openml", _fake_fetch(calls))
    path = ds.download("credit-g", data_dir=tmp_path)

    assert path == tmp_path / "credit-g" / "credit-g.csv" and path.exists()
    meta = json.loads((path.parent / "meta.json").read_text())
    assert meta["openml_id"] == 31 and meta["target"] == "class"
    assert meta["n_rows"] == 3 and len(meta["sha256"]) == 64

    ds.download("credit-g", data_dir=tmp_path)             # already there: no new fetch
    ds.download("credit-g", data_dir=tmp_path, force=True)  # forced: fetch again
    assert calls == [31, 31]


def test_wrong_target_is_caught(tmp_path, monkeypatch):
    def bad_fetch(data_id, **kwargs):
        return SimpleNamespace(frame=pd.DataFrame({"a": [1]}), details={})
    monkeypatch.setattr("sklearn.datasets.fetch_openml", bad_fetch)
    with pytest.raises(ValueError, match="target"):
        ds.download("adult", data_dir=tmp_path)


def test_cli_lists_datasets():
    res = CliRunner().invoke(cli.app, ["datasets"])
    assert res.exit_code == 0, res.output
    assert "credit-g" in res.output and "diamonds" in res.output


def _openml_reachable() -> bool:
    try:  # same route as the download (respects HTTPS proxies)
        urllib.request.urlopen("https://openml.org/api/v1/json/data/31", timeout=10).close()
        return True
    except OSError:
        return False


@pytest.mark.skipif(not _openml_reachable(), reason="openml.org not reachable")
def test_live_download_credit_g(tmp_path):
    path = ds.download("credit-g", data_dir=tmp_path)
    df = pd.read_csv(path)
    assert df.shape == (1000, 21) and set(df["class"]) == {"good", "bad"}
