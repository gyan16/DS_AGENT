import pytest


@pytest.fixture(autouse=True)
def _private_mlflow_store(tmp_path, monkeypatch):
    """Tests never write to the project's MLflow store."""
    monkeypatch.setenv("DSAGENT_MLFLOW_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
