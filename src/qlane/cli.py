"""Command line. Without a subcommand, opens the form."""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from qlane import config, pueue, sbatch
from qlane.launchers import build
from qlane.model import Job, Launcher, Machine, Memory, QlaneError


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="qlane", description="Describe a compute job once; run it with resource "
                                "limits, queued by pueue. Without a subcommand, opens a form.")
    sub = p.add_subparsers(dest="action")
    sub.add_parser("init", help="write a starter config for this machine")
    sub.add_parser("config", help="show the machine, launchers and defaults in effect")
    s = sub.add_parser("submit", help="queue a command", allow_abbrev=False,
                       usage="qlane submit [options] -- command [args...]")
    _job_options(s)
    _queue_options(s)
    s.add_argument("command", nargs=argparse.REMAINDER, help="the command, after --")
    r = sub.add_parser("run", help="run a command now, with the same limits, without the queue", allow_abbrev=False,
                       usage="qlane run [options] -- command [args...]")
    _job_options(r)
    r.add_argument("-i", "--interactive", action="store_true", help="attach the terminal (Docker)")
    r.add_argument("command", nargs=argparse.REMAINDER, help="the command, after --; Docker: a shell when omitted")
    b = sub.add_parser("sbatch", help="queue a Slurm script, one task per --array index", allow_abbrev=False,
                       usage="qlane sbatch [options] script [args...]",
                       description="Reads the job name, CPUs, memory, GPU and array from the #SBATCH lines; options "
                       "given here win. Without them a job gets the machine's maximum, as on most clusters.")
    _job_options(b)
    _queue_options(b)
    b.add_argument("script", type=Path)
    b.add_argument("command", nargs=argparse.REMAINDER, metavar="args")
    c = sub.add_parser("cancel", help="remove a waiting task or stop a running one, containers included")
    c.add_argument("id", type=int, nargs="+")
    return p


def _job_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("-n", "--preview", "--dry-run", action="store_true", help="only show the exact command")
    p.add_argument("-m", "--machine")
    p.add_argument("-l", "--launcher")
    p.add_argument("-t", "--threads", "--cpus", type=int)
    p.add_argument("--memory", help="for example 8G")
    p.add_argument("--gpu", help="GPU number as in nvidia-smi, or none (default)")
    p.add_argument("--wait-vram", type=int, metavar="MIB",
                   help="wait until the GPU has this much free memory (default for queued jobs: from the config)")
    p.add_argument("--wait-vram-timeout", type=int, default=3600, metavar="SEC", help="0: no limit (default: 3600)")
    p.add_argument("--pids", type=int, help="process limit")
    p.add_argument("--label", "--name", help="name of the job (default: from the command)")
    p.add_argument("-e", "--env", action="append", default=[], metavar="NAME=VALUE",
                   help="visible in the queue: use pass_env in the config for secrets")
    p.add_argument("--cwd", "--workspace", type=Path, help="directory to run in (default: the current one)")
    p.add_argument("--data", type=Path, help="data directory instead of the machine's")
    p.add_argument("--image", help="Docker image instead of the launcher's")
    p.add_argument("--net", help="Docker network instead of the launcher's")


def _task_ids(text: str) -> list[int]:
    return [int(t) for t in text.split(",") if t.strip()]


def _queue_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("-g", "--group", help="pueue group (default: the machine's CPU or GPU group)")
    p.add_argument("--after", type=_task_ids, action="extend", default=[], metavar="ID[,ID]",
                   help="wait for these tasks to succeed")


def default_label(command: tuple[str, ...]) -> str:
    """The script's name if there is one, else the program's."""
    script = next((a for a in command if a.endswith((".py", ".sh", ".R", ".jl"))), command[0] if command else "job")
    return Path(script).stem or "job"


def make_job(cfg: config.Config, cwd: Path, command: tuple[str, ...], *, threads: int | None = None,
             memory: str | None = None, gpu: str | None = None, group: str | None = None, label: str | None = None,
             env: tuple[tuple[str, str], ...] = (), after: tuple[int, ...] = (), **more: Any) -> Job:
    d = cfg.defaults
    default_threads = d.get("threads", 1)
    if type(default_threads) is not int:
        raise QlaneError("defaults: threads must be a whole number")
    return Job(command=command, cwd=str(cwd), threads=default_threads if threads is None else threads,
               memory=Memory.parse(memory or d.get("memory", "4G")), gpu=gpu,
               # A project's default group is for CPU jobs; GPU jobs keep going to the machine's GPU group.
               group=group or (d.get("group") if gpu is None else None),
               label=label or default_label(command), env=env, after=after, **more)


def preview(job: Job, machine: Machine, launcher: Launcher) -> str:
    return shlex.join(pueue.add_command(job, machine, build(job, machine, launcher))[:-1]) \
        + "\n  " + shlex.join(build(job, machine, launcher))


def _env(items: list[str]) -> tuple[tuple[str, str], ...]:
    for item in items:
        if "=" not in item:
            raise QlaneError(f"--env needs NAME=VALUE (got {item!r})")
    return tuple(tuple(i.split("=", 1)) for i in items)  # type: ignore[misc]


def run(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    cwd = Path.cwd()
    if args.action == "init":
        path = config.config_path()
        if path.exists():
            raise QlaneError(f"{path} already exists; edit it instead")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(config.starter())
        print(f"wrote {path}\nCheck the limits and GPUs in it before submitting.")
        return
    if args.action == "cancel":
        for task_id in args.id:
            print(pueue.cancel(task_id))
        return
    cfg = config.load(cwd)
    if args.action is None:
        from qlane.form import SubmitForm
        SubmitForm(cfg, cwd).run()
        return
    if args.action == "config":
        m = cfg.machine()
        print(f"config    {config.config_path()}\nproject   {cfg.project or '-'}")
        print(f"machine   {m.name}: up to {m.max_threads} threads, {m.max_memory}; pueue groups "
              f"{m.cpu_group} (CPU), {m.gpu_group} (GPU)")
        print("GPUs      " + (", ".join(f"{k}: {v}" for k, v in m.gpus.items()) or "-"))
        print("launchers " + ", ".join(f"{x.name} ({x.type})" for x in cfg.launchers.values())
              + f"; default {cfg.launcher(None, m).name}")
        return
    machine, launcher, common = _setup(cfg, args, cwd)
    command = tuple(args.command[1:] if args.command[:1] == ["--"] else args.command)
    if args.action == "sbatch":
        jobs = sbatch_jobs(cfg, args, machine, launcher, command, common)
    else:
        if args.action == "run" and not command and launcher.type == "docker":
            command, common["interactive"] = ("bash",), sys.stdin.isatty()
        jobs = [make_job(cfg, command=command, memory=args.memory, label=args.label, threads=args.threads, **common)]
    built = [(job, build(job, machine, launcher)) for job in jobs]          # all of them, before any is queued
    if args.action == "run":
        job, line = built[0]
        if args.preview:
            print(shlex.join(line))
            return
        os.chdir(job.cwd)
        sys.stdout.flush()
        try:
            os.execvp(line[0], line)
        except FileNotFoundError:
            raise QlaneError(f"{line[0]} is not installed") from None
    for job, line in built:
        if args.preview:
            print(preview(job, machine, launcher))
            continue
        task_id = pueue.submit(job, machine, line)
        print(f"queued task {task_id} in {pueue.group_for(job, machine)}: {job.label}")
        if len(built) == 1:
            print(f"  follow: pueue follow {task_id}    cancel: qlane cancel {task_id}")


def _setup(cfg: config.Config, args: argparse.Namespace, cwd: Path) -> tuple[Machine, Launcher, dict[str, Any]]:
    """The machine and launcher with the overrides applied, and the job settings every command shares."""
    machine = cfg.machine(args.machine)
    launcher = cfg.launcher(args.launcher, machine)
    where = (args.cwd or cwd).resolve()
    data = args.data.resolve() if args.data else None
    for path in filter(None, (where, data)):
        if not path.is_dir():
            raise QlaneError(f"no such directory: {path}")
    if data:
        machine = replace(machine, data_dir=str(data))
    if args.image or args.net:
        if launcher.type != "docker":
            raise QlaneError(f"--image and --net need a Docker launcher ({launcher.name} is {launcher.type})")
        launcher = replace(launcher, image=args.image or launcher.image, network=args.net or launcher.network)
    queued = args.action != "run"
    gpu = None if args.gpu == "none" else args.gpu
    if args.wait_vram is None:
        wait = machine.wait_vram.get(gpu, 0) if queued and gpu else 0
    else:
        wait = args.wait_vram
    return machine, launcher, {
        "cwd": where, "gpu": gpu, "env": _env(args.env), "pids": args.pids, "wait_vram": wait,
        "wait_timeout": args.wait_vram_timeout, "group": args.group if queued else None,
        "after": tuple(args.after) if queued else (), "interactive": not queued and args.interactive}


def sbatch_jobs(cfg: config.Config, args: argparse.Namespace, machine: Machine, launcher: Launcher,
                script_args: tuple[str, ...], common: dict[str, Any]) -> list[Job]:
    if not args.script.is_file():
        raise QlaneError(f"no such script: {args.script}")
    path = args.script.resolve()
    s = sbatch.parse(path)
    notes = [f"ignored {', '.join(dict.fromkeys(s.ignored))}"] if s.ignored else []
    cwd, inside = common["cwd"], str(path)
    submit_dir = str(cwd)
    if launcher.type == "docker":
        if not path.is_relative_to(cwd):
            raise QlaneError(f"{path} must be inside {cwd}, the directory mounted in the container")
        inside, submit_dir = f"{launcher.workspace}/{path.relative_to(cwd).as_posix()}", launcher.workspace
    threads, memory = args.threads or s.threads, args.memory or s.memory
    if not args.threads and threads and threads > machine.max_threads:
        notes.append(f"{threads} CPUs reduced to {machine.max_threads}")
        threads = machine.max_threads
    if not args.memory and memory and memory > machine.max_memory:
        notes.append(f"{memory} memory reduced to {machine.max_memory}")
        memory = machine.max_memory
    threads, memory = threads or machine.max_threads, memory or machine.max_memory
    if s.gpus and args.gpu is None:
        if not machine.gpus:
            raise QlaneError(f"{path.name} asks for a GPU, but {machine.name} has none configured")
        common["gpu"] = gpu = machine.default_gpu or next(iter(machine.gpus))
        if args.wait_vram is None:
            common["wait_vram"] = machine.wait_vram.get(gpu, 0)
        if s.gpus > 1:
            notes.append(f"{s.gpus} GPUs reduced to 1")
    for note in notes:
        print(f"qlane: {path.name}: {note}", file=sys.stderr)
    name = args.label or s.name
    env = (("SLURM_JOB_NAME", name), ("SLURM_CPUS_PER_TASK", str(threads)), ("SLURM_SUBMIT_DIR", submit_dir))
    user_env = common.pop("env")

    def job(index: int | None) -> Job:
        extra = () if index is None else (("SLURM_ARRAY_TASK_ID", str(index)),)
        return make_job(cfg, command=("bash", inside, *script_args), threads=threads, memory=str(memory),
                        label=name if index is None else f"{name}[{index}]", env=(*env, *extra, *user_env), **common)
    return [job(None)] if s.array is None else [job(i) for i in s.array]


def main() -> None:
    try:
        run()
    except QlaneError as e:
        sys.exit(f"qlane: {e}")


if __name__ == "__main__":
    main()
