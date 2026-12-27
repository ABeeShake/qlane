"""Read the #SBATCH directives of a Slurm script, so it can run on the local queue."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

from qlane.model import Memory, QlaneError

SHORT = {"-J": "--job-name", "-c": "--cpus-per-task", "-a": "--array", "-G": "--gpus", "-t": "--time",
         "-p": "--partition", "-A": "--account", "-o": "--output", "-e": "--error", "-N": "--nodes", "-n": "--ntasks",
         "-q": "--qos", "-d": "--dependency", "-D": "--chdir"}
USED = {"--job-name", "--cpus-per-task", "--array", "--gres", "--gpus", "--gpus-per-task", "--gpus-per-node", "--mem",
        "--mem-per-cpu"}
# Without effect on one machine's queue: not worth a note.
QUIET = {"--partition", "--account", "--qos", "--output", "--error", "--mail-type", "--mail-user"}


@dataclass
class Script:
    name: str
    threads: int | None = None
    memory: Memory | None = None
    gpus: int = 0
    array: list[int] | None = None
    ignored: list[str] = field(default_factory=list)


def _count(value: str) -> int:
    """gpu, gpu:2, gpu:a100:2, 2, a100:2"""
    last = value.split(":")[-1]
    return int(last) if last.isdigit() else 1


def _memory(value: str) -> Memory:
    return Memory.parse(value + "M" if value.isdigit() else value)        # Slurm's default unit is MB


def expand_array(spec: str) -> list[int]:
    ids: list[int] = []
    for part in spec.split("%", 1)[0].split(","):
        m = re.fullmatch(r"(\d+)(?:-(\d+)(?::(\d+))?)?", part.strip())
        if not m or (m[2] and int(m[2]) < int(m[1])) or m[3] == "0":
            raise QlaneError(f"cannot read --array={spec}")
        ids += range(int(m[1]), int(m[2] or m[1]) + 1, int(m[3] or 1))
    return list(dict.fromkeys(ids))


def _directives(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for line in text.splitlines():
        if line.startswith("#SBATCH"):
            words = shlex.split(line.removeprefix("#SBATCH"), comments=True)
            while words:
                word = words.pop(0)
                if word.startswith("--"):
                    name, eq, value = word.partition("=")
                else:
                    name, value = SHORT.get(word[:2], word[:2]), word[2:].removeprefix("=")
                    eq = value
                if not eq and words and not words[0].startswith("-"):
                    value = words.pop(0)
                out.append((name, value))
        elif line.strip() and not line.lstrip().startswith("#"):
            break                                               # like sbatch: nothing counts after the first command
    return out


def parse(path: Path) -> Script:
    s = Script(name=path.stem)
    per_cpu: Memory | None = None
    try:
        for name, value in _directives(path.read_text(errors="replace")):
            if name == "--job-name":
                s.name = value
            elif name == "--cpus-per-task":
                s.threads = int(value)
            elif name == "--mem":
                s.memory = _memory(value) if value != "0" else None         # 0: all of the machine's memory
            elif name == "--mem-per-cpu":
                per_cpu = _memory(value)
            elif name == "--gres":
                s.gpus = sum(_count(g) for g in value.lower().split(",") if g.startswith("gpu"))
            elif name in USED and name != "--array":
                s.gpus = _count(value)
            elif name == "--array":
                s.array = expand_array(value)
                if "%" in value:
                    s.ignored.append("--array's % limit (the queue group's parallel setting applies)")
            elif name not in QUIET:
                s.ignored.append(name)
    except ValueError as e:
        raise QlaneError(f"{path}: cannot read the #SBATCH lines: {e}") from None
    if per_cpu and s.memory is None:
        s.memory = Memory(per_cpu.mib * (s.threads or 1))
    return s
