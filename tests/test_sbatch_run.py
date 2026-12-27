import os
import shlex
import sys

import pytest

from qlane import cli, launchers, sbatch, wait
from qlane.model import QlaneError


def run_cli(monkeypatch, cwd, *args):
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(sys, "argv", ["qlane", *args])
    cli.main()


def commands(fake):
    return [a for a, _ in fake.calls if a[:2] == ["pueue", "add"]]


@pytest.mark.parametrize(("spec", "ids"), [("0-2", [0, 1, 2]), ("1-9:4", [1, 5, 9]), ("3,5-6%2", [3, 5, 6])])
def test_array(spec, ids):
    assert sbatch.expand_array(spec) == ids


@pytest.mark.parametrize("spec", ["", "a", "5-1", "1-4:0"])
def test_bad_array(spec):
    with pytest.raises(QlaneError):
        sbatch.expand_array(spec)


def test_directives(tmp_path):
    p = tmp_path / "x.sbatch"
    p.write_text("#!/bin/bash\n#SBATCH -J sweep -c4   # note\n#SBATCH --mem-per-cpu 2G\n#SBATCH --gres=gpu:a100:2\n"
                 "#SBATCH --time=1:00\n\necho hi\n#SBATCH --job-name=late\n")
    s = sbatch.parse(p)
    assert (s.name, s.threads, str(s.memory), s.gpus, s.array) == ("sweep", 4, "8G", 2, None)
    assert s.ignored == ["--time"]


def test_sbatch_queues_the_array(cfg_path, tmp_path, fake_pueue, monkeypatch, capsys):
    (tmp_path / "s.sbatch").write_text("#SBATCH --job-name=s\n#SBATCH -c 64\n#SBATCH --gpus=1\n#SBATCH -a 1-2\nx\n")
    run_cli(monkeypatch, tmp_path, "sbatch", "s.sbatch", "--seed", "1")
    added = commands(fake_pueue)
    assert len(added) == 2
    line = " ".join(added[1])
    assert "SLURM_ARRAY_TASK_ID=2" in line and "SLURM_CPUS_PER_TASK=12" in line and "--seed 1" in line
    assert "gpu" in added[0] and "64 CPUs reduced to 12" in capsys.readouterr().err


def test_sbatch_in_docker_uses_the_mounted_path(cfg_path, tmp_path, fake_pueue, monkeypatch):
    (tmp_path / "s.sh").write_text("x\n")
    run_cli(monkeypatch, tmp_path, "sbatch", "-l", "container", "s.sh")
    assert "/workspace/s.sh" in commands(fake_pueue)[0][-1]


def test_run_replaces_the_process(cfg_path, tmp_path, fake_pueue, monkeypatch):
    seen = []

    def execvp(file, argv):
        seen.append(argv)
        raise SystemExit(0)                    # the real one never returns

    monkeypatch.setattr(os, "execvp", execvp)
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, tmp_path, "run", "--memory", "2G", "--", "echo", "a b")
    assert seen[0][0] == "systemd-run" and seen[0][-2:] == ["echo", "a b"]


def test_describe_reads_back_what_build_writes(cfg, tmp_path):
    for name in ("native", "container"):
        machine = cfg.machine(None)
        job = cli.make_job(cfg, tmp_path, ("python", "a b.py"), threads=3, memory="5G", gpu="1", wait_vram=100)
        line = shlex.join(launchers.build(job, machine, cfg.launcher(name, machine)))
        got = launchers.describe(line)
        assert (got.command, got.threads, str(got.memory), got.gpu) == ("python 'a b.py'", 3, "5G", "1")
        assert (got.container == job.unit) is (name == "container")
    assert launchers.describe("echo 'unclosed").command == "echo 'unclosed"


def test_wait(monkeypatch):
    replies = iter([["100, 1000"], ["python, 900"], ["600, 1000"]])
    monkeypatch.setattr(wait, "_smi", lambda *a: next(replies))
    monkeypatch.setattr(wait.time, "sleep", lambda s: None)
    wait.wait("1", 500, 0)
    monkeypatch.setattr(wait, "_smi", lambda *a: ["100, 1000"])
    with pytest.raises(SystemExit, match="never"):
        wait.wait("1", 5000, 0)
