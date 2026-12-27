import json

import pytest

from qlane import config, pueue

CONFIG = """
[defaults]
threads = 2
memory = "4G"
[machines.box]
max_threads = 12
max_memory = "36G"
data_dir = "/srv/sims"
cpu_group = "cpu"
gpu_group = "gpu"
[machines.box.gpus]
"1" = "RTX 2080 Ti"
[launchers.native]
type = "systemd"
slice = "research.slice"
nice = 10
io_level = 7
[launchers.container]
type = "docker"
image = "img:1"
"""


@pytest.fixture
def cfg_path(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    path = tmp_path / "xdg/qlane/config.toml"
    path.parent.mkdir(parents=True)
    path.write_text(CONFIG)
    return path


@pytest.fixture
def cfg(cfg_path, tmp_path):
    return config.load(tmp_path)


@pytest.fixture
def fake_pueue(monkeypatch):
    """Records commands instead of running them."""
    calls = []
    tasks = {}

    def run(args, env=None):
        calls.append((args, env))
        if args[:2] == ["pueue", "status"]:
            return json.dumps({"tasks": tasks, "groups": {"cpu": {}, "default": {}, "gpu": {}}})
        return "7\n" if args[:2] == ["pueue", "add"] else ""

    monkeypatch.setattr(pueue, "_run", run)
    run.calls, run.tasks = calls, tasks
    return run
