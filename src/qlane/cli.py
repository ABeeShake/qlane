"""Command line. Without a subcommand, opens the form."""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from qlane import config, pueue
from qlane.launchers import build
from qlane.model import Job, Launcher, Machine, Memory, QlaneError


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="qlane", description="Describe a compute job once; run it with resource "
                                "limits, queued by pueue. Without a subcommand, opens a form.")
    sub = p.add_subparsers(dest="action")
    sub.add_parser("init", help="write a starter config for this machine")
    sub.add_parser("config", help="show the machine, launchers and defaults in effect")
    s = sub.add_parser("submit", help="queue a command", usage="qlane submit [options] -- command [args...]")
    s.add_argument("-n", "--preview", action="store_true", help="show the exact command without queuing it")
    s.add_argument("-m", "--machine")
    s.add_argument("-l", "--launcher")
    s.add_argument("-t", "--threads", type=int)
    s.add_argument("--memory", help="for example 8G")
    s.add_argument("--gpu", help="GPU number as in nvidia-smi (default: none)")
    s.add_argument("-g", "--group", help="pueue group (default: the machine's CPU or GPU group)")
    s.add_argument("--label", help="name shown in the queue (default: from the command)")
    s.add_argument("-e", "--env", action="append", default=[], metavar="NAME=VALUE",
                   help="visible in the queue: use pass_env in the config for secrets")
    s.add_argument("--after", type=int, action="append", default=[], metavar="ID", help="wait for this task")
    s.add_argument("command", nargs="*", help="the command, after --")
    c = sub.add_parser("cancel", help="remove a waiting task or stop a running one, containers included")
    c.add_argument("id", type=int, nargs="+")
    return p


def default_label(command: tuple[str, ...]) -> str:
    """The script's name if there is one, else the program's."""
    script = next((a for a in command if a.endswith((".py", ".sh", ".R", ".jl"))), command[0] if command else "job")
    return Path(script).stem or "job"


def make_job(cfg: config.Config, cwd: Path, command: tuple[str, ...], *, threads: int | None = None,
             memory: str | None = None, gpu: str | None = None, group: str | None = None, label: str | None = None,
             env: tuple[tuple[str, str], ...] = (), after: tuple[int, ...] = ()) -> Job:
    d = cfg.defaults
    default_threads = d.get("threads", 1)
    if type(default_threads) is not int:
        raise QlaneError("defaults: threads must be a whole number")
    return Job(command=command, cwd=str(cwd), threads=default_threads if threads is None else threads,
               memory=Memory.parse(memory or d.get("memory", "4G")), gpu=gpu,
               # A project's default group is for CPU jobs; GPU jobs keep going to the machine's GPU group.
               group=group or (d.get("group") if gpu is None else None),
               label=label or default_label(command), env=env, after=after)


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
    machine = cfg.machine(args.machine)
    launcher = cfg.launcher(args.launcher, machine)
    job = make_job(cfg, cwd, tuple(args.command), threads=args.threads, memory=args.memory, gpu=args.gpu,
                   group=args.group, label=args.label, env=_env(args.env), after=tuple(args.after))
    if args.preview:
        print(preview(job, machine, launcher))
        return
    task_id = pueue.submit(job, machine, build(job, machine, launcher))
    print(f"queued task {task_id} in {pueue.group_for(job, machine)}: {job.label}\n"
          f"  follow: pueue follow {task_id}    cancel: qlane cancel {task_id}")


def main() -> None:
    try:
        run()
    except QlaneError as e:
        sys.exit(f"qlane: {e}")


if __name__ == "__main__":
    main()
