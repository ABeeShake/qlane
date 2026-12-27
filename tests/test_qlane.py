import shlex
import tomllib

import pytest

from qlane import cli, config, pueue
from qlane.form import SubmitForm
from qlane.launchers import build
from qlane.model import Memory, QlaneError


def job(cfg, tmp_path, *command, **kw):
    return cli.make_job(cfg, tmp_path, command or ("python", "a.py"), **kw)


def built(cfg, j, launcher):
    m = cfg.machine()
    return build(j, m, cfg.launcher(launcher, m))


@pytest.mark.parametrize("text,shown", [("36G", "36G"), ("512m", "512M"), ("1.5G", "1536M"), ("1T", "1024G"),
                                        ("8GiB", "8G")])
def test_memory(text, shown):
    assert str(Memory.parse(text)) == shown


@pytest.mark.parametrize("text", ["", "8", "-1G", "lots", "1M"])
def test_bad_memory(text):
    with pytest.raises(QlaneError):
        Memory.parse(text)


def test_systemd_limits_and_gpu_numbering(cfg, tmp_path):
    cmd = built(cfg, job(cfg, tmp_path, threads=3, memory="8G", gpu="1"), "native")
    assert cmd[0] == "systemd-run" and {"--slice=research.slice", "--expand-environment=no"} <= set(cmd)
    assert {"CPUQuota=300%", "MemoryMax=8G", "MemorySwapMax=0", "TasksMax=512"} <= set(cmd)
    # Both are needed: without the order, CUDA may number the cards differently from nvidia-smi.
    assert {"CUDA_DEVICE_ORDER=PCI_BUS_ID", "CUDA_VISIBLE_DEVICES=1", "OMP_NUM_THREADS=3"} <= set(cmd)
    assert cmd[-2:] == ["python", "a.py"]


def test_no_gpu_hides_all_gpus(cfg, tmp_path):
    for launcher in ("native", "container"):
        cmd = built(cfg, job(cfg, tmp_path), launcher)
        assert "CUDA_VISIBLE_DEVICES=" in cmd and not any("nvidia.com" in a for a in cmd)


def test_docker_is_confined(cfg, tmp_path):
    cmd = built(cfg, job(cfg, tmp_path, memory="8G", gpu="1"), "container")
    assert {"--network=none", "--cap-drop=ALL", "--memory=8G", "--memory-swap=8G", "nvidia.com/gpu=1",
            f"{tmp_path}:/workspace:rw", "/srv/sims:/data:rw", "SIM_DATA_DIR=/data"} <= set(cmd)
    assert cmd[-3:] == ["img:1", "python", "a.py"]


@pytest.mark.parametrize("kw", [{"threads": 0}, {"threads": 13}, {"memory": "37G"}, {"gpu": "0"},
                                {"env": (("BAD NAME", "x"),)}])
def test_limits_are_enforced(cfg, tmp_path, kw):
    with pytest.raises(QlaneError):
        built(cfg, job(cfg, tmp_path, **kw), "native")


def test_project_file_adds_launchers_but_not_machines(cfg_path, tmp_path):
    project = tmp_path / "qlane.toml"
    project.write_text('[defaults]\nlauncher = "mine"\n[launchers.mine]\ntype = "docker"\nimage = "p:1"\n')
    sub = tmp_path / "a/b"
    sub.mkdir(parents=True)
    cfg = config.load(sub)
    assert cfg.launcher(None, cfg.machine()).image == "p:1"
    project.write_text('[machines.box]\nmax_threads = 99\nmax_memory = "999G"\n')
    with pytest.raises(QlaneError, match="machines not allowed"):
        config.load(tmp_path)


def test_config_typos_are_reported(cfg_path, tmp_path):
    cfg_path.write_text(cfg_path.read_text().replace("io_level", "iolevel"))
    with pytest.raises(QlaneError, match="iolevel"):
        config.load(tmp_path)


def test_starter_config_is_valid(cfg_path, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "detect_gpus", lambda: {"0": "GPU A"})
    cfg_path.write_text(config.starter())
    cfg = config.load(tmp_path)
    assert cfg.machine().gpus == {"0": "GPU A"}
    built(cfg, job(cfg, tmp_path), None)
    assert tomllib.loads(config.starter())


def test_submit_quotes_groups_and_keeps_secrets_out(cfg_path, tmp_path, fake_pueue, monkeypatch, capsys):
    monkeypatch.setenv("MY_API_KEY", "s3cret")
    monkeypatch.chdir(tmp_path)
    cli.run(["submit", "--gpu", "1", "--", "python", "a b.py", "--x", "$HOME; ls"])
    args, env = fake_pueue.calls[-1]
    assert args[args.index("--group") + 1] == "gpu"
    assert shlex.split(args[-1])[-4:] == ["python", "a b.py", "--x", "$HOME; ls"]
    assert "MY_API_KEY" not in env and "PATH" in env
    assert "queued task 7" in capsys.readouterr().out


def test_pass_env_sends_the_name_not_the_value(cfg_path, tmp_path, fake_pueue, monkeypatch):
    cfg_path.write_text(cfg_path.read_text().replace("[machines.box]\n", '[machines.box]\npass_env = ["KEY"]\n'))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(QlaneError, match="KEY not set"):
        cli.run(["submit", "--", "true"])
    monkeypatch.setenv("KEY", "s3cret")
    cli.run(["submit", "-l", "container", "--", "true"])
    args, env = fake_pueue.calls[-1]
    assert env["KEY"] == "s3cret" and "s3cret" not in " ".join(args) and "-e KEY " in args[-1]


def test_unknown_group_and_preview(cfg_path, tmp_path, fake_pueue, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(QlaneError, match="no group"):
        cli.run(["submit", "-g", "nope", "--", "true"])
    fake_pueue.calls.clear()
    cli.run(["submit", "-n", "--", "python", "sim.py"])
    assert fake_pueue.calls == [] and "--label sim" in capsys.readouterr().out


def test_cancel_stops_the_container(cfg, tmp_path, fake_pueue):
    j = job(cfg, tmp_path)
    running = {"Running": {}}
    fake_pueue.tasks.update({
        "1": {"command": shlex.join(built(cfg, j, "container")), "status": running},
        "2": {"command": shlex.join(built(cfg, j, "native")), "status": running},
        "3": {"command": "x", "status": {"Queued": {}}}, "4": {"command": "x", "status": {"Done": {}}}})
    for i in (1, 2, 3, 4):
        pueue.cancel(i)
    done = [a for a, _ in fake_pueue.calls if a[1] != "status"]
    assert done == [["docker", "stop", "--time", "10", j.unit], ["pueue", "kill", "2"], ["pueue", "remove", "3"]]


async def test_form(cfg, tmp_path, fake_pueue):
    app = SubmitForm(cfg, tmp_path)
    async with app.run_test(size=(110, 45)) as pilot:
        assert app.query_one("#submit").disabled
        assert app.focused is app.query_one("#command")
        app.query_one("#command").value = "python 'unclosed"
        await pilot.pause()
        assert app.query_one("#preview").has_class("error") and app.ready is None
        app.query_one("#command").value = "python sim.py --seed 1"
        app.query_one("#threads").value = "99"
        await pilot.pause()
        assert app.ready is None
        app.query_one("#threads").value = "4"
        app.query_one("#gpu").value = "1"
        await pilot.pause()
        first = app.ready[0]
        await pilot.press("ctrl+s")
        await pilot.pause()
        args, _ = fake_pueue.calls[-1]
        assert args[:2] == ["pueue", "add"] and "gpu" in args and first.unit in args[-1]
        assert app.ready[0].unit != first.unit
