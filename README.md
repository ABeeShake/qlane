# qlane

Describe a compute job once (command, threads, memory, GPU). qlane turns it into a resource-limited command for
systemd or Docker, shows you exactly what will run, and queues it with [pueue](https://github.com/Nukesor/pueue).

## Install

Needs Linux, Python 3.11+, a running `pueued`, and systemd 254+ or Docker for the launchers that
use them.

```bash
uv tool install --editable .
qlane init          # writes ~/.config/qlane/config.toml from this machine's hardware; check it
```

## Use

```bash
qlane                                                        # form with a live preview
qlane submit -t 4 --memory 8G -- python sim.py --seed 1      # queue a command
qlane submit -n --gpu 1 -l container -- python train.py      # -n: only show what would run
qlane submit --after 12 -- python plot.py                    # start once task 12 has succeeded
qlane cancel 12                                              # stop or remove a task
qlane run -t 4 -- python sim.py                              # run now, same limits, no queue
qlane run -l container -i                                    # shell in the container
qlane sbatch sweep.sbatch --seed 1                           # queue a Slurm script, one task per array index
qlane config                                                 # limits, GPUs and launchers in effect
```

Use `pueue status`, `pueue follow ID` and `pueue log ID` to watch jobs.

The command runs as typed, without a shell. For pipes or variables use `-- bash -c 'a | b'`.

**Stop jobs with `qlane cancel`, not `pueue kill`:** `pueue kill` ends the `docker` client but leaves its container
running.

## Slurm scripts

`qlane sbatch` reads the job name, CPUs, memory, GPU and array from the `#SBATCH` lines, and sets `SLURM_JOB_NAME`,
`SLURM_CPUS_PER_TASK`, `SLURM_SUBMIT_DIR` and `SLURM_ARRAY_TASK_ID`. It reduces CPUs and memory to the machine's limits,
runs one GPU per job, and prints a note for anything else it ignores, such as `--time`.

## See the queue in RunFleet

qlane is also a [RunFleet](https://github.com/Yuanpeng-Li/runfleet) backend: pueue queues appear next to Slurm
clusters, with logs, cancel and run again. The other machine needs only `pueue`. This needs a RunFleet that accepts
scheduler plugins as `backend` (0.10.1 does not):

```bash
uv tool install --editable ../runfleet --with-editable .
```

```toml
# ~/.config/runfleet/config.toml
[[host]]
name = "homeserver"
ssh = "local"            # or an ssh alias
backend = "pueue"
```

## Configure

The machine config sets the limits. Jobs that exceed them, or ask for a GPU that is not listed, are refused.

```toml
[machines.homeserver]
max_threads = 12
max_memory = "36G"
data_dir = "/srv/simulations"        # SIM_DATA_DIR for the job; /data inside containers
cpu_group = "cpu"                    # pueue groups
gpu_group = "gpu"
pass_env = ["WANDB_API_KEY"]         # copied from your shell by name

default_gpu = "1"                    # for Slurm scripts, which only ask for "a GPU"
wait_vram = { "1" = 9000 }           # queued jobs wait for this much free GPU memory (MiB); see --wait-vram

[machines.homeserver.gpus]           # numbered as in nvidia-smi
"1" = "RTX 2080 Ti"

[launchers.native]
type = "systemd"                     # also: docker, plain (no limits)
slice = "research.slice"
nice = 10
io_level = 7

[launchers.container]
type = "docker"
image = "python:3.12-slim"
network = "none"
gpu_flag = "cdi"                     # or "gpus" for docker's --gpus
```

A project can keep a `qlane.toml` with its own `[launchers.*]` and `[defaults]` (`launcher`, `threads`, `memory`,
`group`). It cannot define machines, so it cannot raise a limit. It can choose what Docker runs and mounts, so read the
preview before submitting from a project you do not trust.

| Setting | systemd | Docker |
|---|---|---|
| threads | `CPUQuota`, thread variables | `--cpus`, thread variables |
| memory (no swap) | `MemoryMax` | `--memory` |
| GPU | `CUDA_VISIBLE_DEVICES`, in PCI order | `--device` or `--gpus` |
| process limit | `TasksMax` | `--pids-limit` |

pueue stores the submitting shell's environment with each task. qlane passes on only basics such as `PATH`, plus
`pass_env`, so API keys do not end up in the queue by accident.

## Limits so far

- Submits to pueue on the local machine only. Slurm and remote machines are planned.
- One GPU per job.

## Develop

```bash
uv run --with-editable ../runfleet pytest      # without RunFleet its tests are skipped
uv run ruff check .
```

## License

[MIT](LICENSE)
