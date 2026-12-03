"""Sandbox isolation tests. Need a running Docker daemon; skipped otherwise."""

import pytest

docker = pytest.importorskip("docker")

try:
    docker.from_env().ping()
except Exception:  # noqa: BLE001
    pytest.skip("Docker daemon not available", allow_module_level=True)

from dsagent.sandbox.runner import SandboxRunner


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    r = SandboxRunner(timeout_s=30, memory="512m", cpus=1,
                      workspace=tmp_path_factory.mktemp("sandbox"))
    r.ensure_image()
    return r


def test_runs_code_and_collects_artifacts(runner):
    res = runner.run(
        "import pandas as pd, sklearn, lightgbm\n"
        "pd.DataFrame({'a': [1, 2]}).to_csv('/output/out.csv', index=False)\n"
        "print('ok', sklearn.__version__)"
    )
    assert res.ok, res.for_llm()
    assert "ok" in res.stdout
    assert res.artifacts == ["out.csv"]


def test_traceback_is_returned(runner):
    res = runner.run("import pandas as pd\npd.read_csv('/data/missing.csv')")
    assert not res.ok and res.exit_code == 1
    assert "FileNotFoundError" in res.stderr


def test_network_is_blocked(runner):
    res = runner.run(
        "import socket\n"
        "socket.create_connection(('8.8.8.8', 53), timeout=3)\n"
        "print('CONNECTED')"
    )
    assert not res.ok
    assert "CONNECTED" not in res.stdout


def test_timeout_kills_container(runner):
    res = runner.run("import time\ntime.sleep(60)", timeout_s=3)
    assert res.timed_out and not res.ok
    assert res.duration_s < 15


def test_memory_cap_kills_container(runner):
    res = runner.run("x = bytearray(2 * 1024**3)\nprint('allocated')")
    assert not res.ok
    assert "allocated" not in res.stdout


def test_data_is_read_only(runner, tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.csv").write_text("a,b\n1,2\n")
    res = runner.run(
        "import pandas as pd\n"
        "print(pd.read_csv('/data/train.csv').shape)\n"
        "open('/data/train.csv', 'w').write('hacked')",
        data_dir=data,
    )
    assert "(1, 2)" in res.stdout
    assert not res.ok and "Read-only file system" in res.stderr
    assert (data / "train.csv").read_text() == "a,b\n1,2\n"


def test_root_filesystem_is_read_only(runner):
    res = runner.run("open('/work/evil.py', 'w').write('x')")
    assert not res.ok
