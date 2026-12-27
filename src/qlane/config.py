"""Load the machine config (~/.config/qlane/config.toml) and an optional project file (qlane.toml).

The project file may add launchers and change defaults. It cannot define machines, so it cannot raise a limit.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tomllib
from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from typing import Any

from qlane.model import Launcher, Machine, Memory, QlaneError

PROJECT_FILE = "qlane.toml"
DEFAULT_KEYS = {"launcher", "threads", "memory", "group"}


def config_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "qlane" / "config.toml"


@dataclass(frozen=True)
class Config:
    machines: dict[str, Machine]
    launchers: dict[str, Launcher]
    default_machine: str
    defaults: dict[str, Any]
    project: Path | None = None

    def machine(self, name: str | None = None) -> Machine:
        return _pick(self.machines, name or self.default_machine, "machine")

    def launcher(self, name: str | None, machine: Machine) -> Launcher:
        chosen = name or self.defaults.get("launcher") or machine.launcher or next(iter(self.launchers))
        return _pick(self.launchers, chosen, "launcher")


def _pick(table: dict[str, Any], name: str, what: str) -> Any:
    if name not in table:
        raise QlaneError(f"unknown {what} {name!r}; available: {', '.join(table)}")
    return table[name]


def _read(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise QlaneError(f"{path}: {e}") from None


def _make(cls: type, name: str, raw: Any, where: str) -> Any:
    if not isinstance(raw, dict):
        raise QlaneError(f"{where} must be a table")
    known = {f.name: f for f in fields(cls)}
    if unknown := set(raw) - set(known) | set(raw) & {"name"}:
        raise QlaneError(f"{where}: unknown setting {', '.join(sorted(unknown))}")
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
    missing = [n for n, f in known.items()
               if n not in ("name", *values) and f.default is MISSING and f.default_factory is MISSING]
    if missing:
        raise QlaneError(f"{where}: missing {', '.join(missing)}")
    if "max_memory" in values:
        values["max_memory"] = Memory.parse(values["max_memory"])
    for key in ("max_threads", "max_pids"):
        if key in values and (type(values[key]) is not int or values[key] < 1):
            raise QlaneError(f"{where}: {key} must be a positive whole number")
    for gpu in [*values.get("wait_vram", {}), *filter(None, [values.get("default_gpu")])]:
        if gpu not in values.get("gpus", {}):
            raise QlaneError(f"{where}: GPU {gpu!r} is not listed under gpus")
    if "data_dir" in values:
        values["data_dir"] = str(Path(values["data_dir"]).expanduser())
    return cls(name=name, **values)


def find_project(start: Path) -> Path | None:
    return next((d / PROJECT_FILE for d in (start, *start.parents) if (d / PROJECT_FILE).is_file()), None)


def load(cwd: Path, path: Path | None = None) -> Config:
    path = path or config_path()
    if not path.is_file():
        raise QlaneError(f"no config at {path}; create one with: qlane init")
    raw = _read(path)
    _only(raw, {"default_machine", "defaults", "machines", "launchers"}, path)
    machines = {n: _make(Machine, n, m, f"{path}: machines.{n}") for n, m in raw.get("machines", {}).items()}
    launchers = {n: _make(Launcher, n, v, f"{path}: launchers.{n}") for n, v in raw.get("launchers", {}).items()}
    defaults = dict(raw.get("defaults", {}))

    project = find_project(cwd)
    if project:
        extra = _read(project)
        _only(extra, {"defaults", "launchers"}, project)
        launchers |= {n: _make(Launcher, n, v, f"{project}: launchers.{n}")
                      for n, v in extra.get("launchers", {}).items()}
        defaults |= extra.get("defaults", {})
    if not machines or not launchers:
        raise QlaneError(f"{path}: define at least one machine and one launcher")
    if unknown := set(defaults) - DEFAULT_KEYS:
        raise QlaneError(f"defaults: unknown setting {', '.join(sorted(unknown))}")
    for m in machines.values():
        if m.queue != "pueue":
            raise QlaneError(f"machine {m.name}: queue {m.queue!r} is not supported yet (only pueue)")
    return Config(machines, launchers, raw.get("default_machine") or next(iter(machines)), defaults, project)


def _only(raw: dict[str, Any], allowed: set[str], path: Path) -> None:
    if unknown := set(raw) - allowed:
        raise QlaneError(f"{path}: {', '.join(sorted(unknown))} not allowed here")


def detect_gpus() -> dict[str, str]:
    if not shutil.which("nvidia-smi"):
        return {}
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=20)
    rows = [line.split(",", 1) for line in out.stdout.splitlines() if "," in line] if out.returncode == 0 else []
    return {i.strip(): name.strip() for i, name in rows}


def starter() -> str:
    """A first config from this machine's hardware, leaving a quarter of it for everything else."""
    cpus = os.cpu_count() or 1
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 1024**3
    name = "".join(c if c.isalnum() else "-" for c in socket.gethostname()) or "local"
    gpus = "\n".join(f'"{i}" = "{n}"' for i, n in detect_gpus().items())
    return f"""\
# qlane machine config. A project can add launchers and defaults in its own {PROJECT_FILE}.
default_machine = "{name}"

[defaults]
launcher = "native"
threads = {max(1, cpus // 4)}
memory = "{max(1, ram // 8)}G"

[machines.{name}]
queue = "pueue"
max_threads = {max(1, cpus * 3 // 4)}
max_memory = "{max(1, ram * 3 // 4)}G"
# data_dir = "/path/to/outputs"     # exported as SIM_DATA_DIR; mounted at /data in containers
cpu_group = "default"               # pueue group for jobs without a GPU
# wait_vram = {{ "0" = 8000 }}       # free MiB a queued job waits for on that GPU
gpu_group = "default"               # pueue group for GPU jobs
# pass_env = ["WANDB_API_KEY"]      # variables to copy from your shell; nothing else is passed on

# GPUs jobs may use, numbered as in nvidia-smi. Delete the ones to keep free.
[machines.{name}.gpus]
{gpus}

[launchers.native]
type = "systemd"
nice = 10
io_level = 7
# slice = "research.slice"

[launchers.container]
type = "docker"
image = "python:3.12-slim"
network = "none"
"""
