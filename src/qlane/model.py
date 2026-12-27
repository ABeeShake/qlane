"""Job, machine and launcher descriptions. No I/O here."""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass, field

UNITS = {"M": 1024**2, "G": 1024**3, "T": 1024**4}
ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class QlaneError(Exception):
    """A problem the user can fix; shown without a traceback."""


@dataclass(frozen=True, order=True)
class Memory:
    """A memory size. systemd, Docker and Slurm all read "<n>M" as MiB, so MiB is the common form."""

    mib: int

    @classmethod
    def parse(cls, text: str) -> Memory:
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([MGT])(?:i?B)?\s*", str(text), re.IGNORECASE)
        if not m:
            raise QlaneError(f"memory must look like 512M, 8G or 1T (got {text!r})")
        mib = int(float(m[1]) * UNITS[m[2].upper()] / UNITS["M"])
        if mib < 16:
            raise QlaneError(f"memory is too small: {text!r} (at least 16M)")
        return cls(mib)

    def __str__(self) -> str:
        return f"{self.mib // 1024}G" if self.mib % 1024 == 0 else f"{self.mib}M"


@dataclass(frozen=True)
class Launcher:
    name: str
    type: str                          # systemd | docker | plain
    # systemd
    slice: str | None = None
    nice: int = 0
    io_level: int | None = None        # best-effort I/O priority, 0 (high) to 7 (low)
    # docker
    image: str | None = None
    network: str = "none"
    workspace: str = "/workspace"      # where the job's directory is mounted
    data_mount: str = "/data"
    gpu_flag: str = "cdi"              # cdi: --device nvidia.com/gpu=N ; gpus: --gpus device=N
    tmpfs_size: str = "2g"
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class Machine:
    name: str
    max_threads: int
    max_memory: Memory
    queue: str = "pueue"
    max_pids: int = 512
    data_dir: str | None = None
    data_env: str = "SIM_DATA_DIR"
    gpus: dict[str, str] = field(default_factory=dict)      # index as nvidia-smi shows it -> description
    default_gpu: str | None = None     # for Slurm scripts, which ask for "a GPU" (default: the first of `gpus`)
    wait_vram: dict[str, int] = field(default_factory=dict)  # GPU index -> free MiB a queued job waits for
    cpu_group: str = "default"
    gpu_group: str = "default"
    pass_env: tuple[str, ...] = ()     # variables copied from the submitting shell, by name
    launcher: str | None = None        # default launcher


@dataclass(frozen=True)
class Job:
    command: tuple[str, ...]
    cwd: str
    threads: int
    memory: Memory
    gpu: str | None = None
    group: str | None = None
    label: str = "job"
    env: tuple[tuple[str, str], ...] = ()
    after: tuple[int, ...] = ()
    pids: int | None = None
    wait_vram: int = 0                 # free MiB to wait for on the GPU; 0: do not wait
    wait_timeout: int = 3600           # seconds; 0: no limit
    interactive: bool = False
    token: str = field(default_factory=lambda: secrets.token_hex(3))

    @property
    def unit(self) -> str:
        """Unique name of the systemd scope or container, so a job can be found again."""
        safe = re.sub(r"[^A-Za-z0-9_-]+", "-", self.label).strip("-")[:40] or "job"
        return f"qlane-{safe}-{self.token}"


def check(job: Job, machine: Machine) -> None:
    """Refuse a job the machine's owner did not allow for."""
    if not job.command:
        raise QlaneError("no command given")
    if not 1 <= job.threads <= machine.max_threads:
        raise QlaneError(f"threads must be between 1 and {machine.max_threads} on {machine.name} (got {job.threads})")
    if job.memory > machine.max_memory:
        raise QlaneError(f"memory must be at most {machine.max_memory} on {machine.name} (got {job.memory})")
    if job.gpu is not None and job.gpu not in machine.gpus:
        known = ", ".join(f"{k} ({v})" for k, v in machine.gpus.items()) or "none configured"
        raise QlaneError(f"GPU {job.gpu} is not available on {machine.name}; available: {known}")
    if job.pids is not None and not 1 <= job.pids <= machine.max_pids:
        raise QlaneError(f"pids must be between 1 and {machine.max_pids} on {machine.name} (got {job.pids})")
    if job.wait_vram < 0 or job.wait_timeout < 0:
        raise QlaneError("the memory and time to wait for cannot be negative")
    if job.wait_vram and job.gpu is None:
        raise QlaneError("waiting for GPU memory needs a GPU")
    for name, _ in job.env:
        if not ENV_NAME.match(name):
            raise QlaneError(f"invalid environment variable name: {name!r}")
