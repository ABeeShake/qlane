"""Turn a job into the exact command that runs it. Pure functions: no processes are started here."""

from __future__ import annotations

import os

from qlane.model import Job, Launcher, Machine, QlaneError, check

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def build(job: Job, machine: Machine, launcher: Launcher) -> list[str]:
    check(job, machine)
    try:
        builder = {"systemd": _systemd, "docker": _docker, "plain": _plain}[launcher.type]
    except KeyError:
        raise QlaneError(f"launcher {launcher.name}: unknown type {launcher.type!r}") from None
    return builder(job, machine, launcher)


def _host_env(job: Job, machine: Machine) -> list[str]:
    # nvidia-smi numbers GPUs by PCI bus, CUDA by speed unless told otherwise: without CUDA_DEVICE_ORDER,
    # "GPU 1" can be a different card than the one nvidia-smi calls 1.
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": job.gpu or ""}
    env |= dict.fromkeys(THREAD_VARS, str(job.threads))
    if machine.data_dir:
        env[machine.data_env] = machine.data_dir
    env |= dict(job.env)
    return ["env", *(f"{k}={v}" for k, v in env.items())]


def _priority(launcher: Launcher) -> list[str]:
    out = ["nice", "-n", str(launcher.nice)] if launcher.nice else []
    if launcher.io_level is not None:
        out += ["ionice", "-c", "2", "-n", str(launcher.io_level)]
    return out


def _plain(job: Job, machine: Machine, launcher: Launcher) -> list[str]:
    return [*_priority(launcher), *_host_env(job, machine), *job.command]


def _systemd(job: Job, machine: Machine, launcher: Launcher) -> list[str]:
    # systemd-run expands $NAME in arguments by default, which would silently change the command.
    cmd = ["systemd-run", "--user", "--scope", "--collect", "--quiet", "--expand-environment=no", f"--unit={job.unit}"]
    if launcher.slice:
        cmd.append(f"--slice={launcher.slice}")
    cmd += [
        "-p", f"CPUQuota={job.threads * 100}%",
        "-p", f"MemoryMax={job.memory}",
        "-p", "MemorySwapMax=0",
        "-p", f"TasksMax={machine.max_pids}",
    ]
    return [*cmd, *_plain(job, machine, launcher)]


def _docker(job: Job, machine: Machine, launcher: Launcher) -> list[str]:
    if not launcher.image:
        raise QlaneError(f"launcher {launcher.name}: set image")
    for path in filter(None, (job.cwd, machine.data_dir)):
        if ":" in path:
            raise QlaneError(f"Docker cannot mount a path containing ':': {path}")
    cmd = [
        "docker", "run", "--rm", "--init", "--name", job.unit,
        "--user", f"{os.getuid()}:{os.getgid()}",
        f"--network={launcher.network}",
        "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
        "--tmpfs", f"/tmp:rw,nosuid,size={launcher.tmpfs_size}",
        f"--cpus={job.threads}",
        f"--memory={job.memory}", f"--memory-swap={job.memory}",      # equal values: no swap
        f"--pids-limit={machine.max_pids}",
    ]
    if job.gpu is None:
        cmd += ["-e", "CUDA_VISIBLE_DEVICES="]
    elif launcher.gpu_flag == "cdi":
        cmd += ["--device", f"nvidia.com/gpu={job.gpu}"]
    else:
        cmd += ["--gpus", f"device={job.gpu}"]
    for var in THREAD_VARS:
        cmd += ["-e", f"{var}={job.threads}"]
    if machine.data_dir:
        cmd += ["-v", f"{machine.data_dir}:{launcher.data_mount}:rw", "-e", f"{machine.data_env}={launcher.data_mount}"]
    for name in machine.pass_env:
        cmd += ["-e", name]                                           # by name: the value stays out of the command
    for k, v in job.env:
        cmd += ["-e", f"{k}={v}"]
    cmd += ["-v", f"{job.cwd}:{launcher.workspace}:rw", "-w", launcher.workspace, *launcher.extra_args]
    return [*cmd, launcher.image, *job.command]
