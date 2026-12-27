"""The submit form."""

from __future__ import annotations

import shlex
from pathlib import Path

from textual import on
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Footer, Header, Input, Label, Select, Static

from qlane import pueue
from qlane.cli import make_job, preview
from qlane.config import Config
from qlane.launchers import build
from qlane.model import Job, Launcher, Machine, QlaneError

NO_GPU = "none"
AUTO = "auto"


class SubmitForm(App[None]):
    TITLE = "qlane"
    CSS = """
    VerticalScroll { padding: 1 2; }
    .row { height: auto; }
    .field { width: 1fr; height: auto; margin-right: 1; }
    #preview { border: round $primary; padding: 0 1; margin-top: 1; height: auto; }
    #preview.error { border: round $error; color: $error; }
    #message { margin: 1 0; height: auto; }
    """
    BINDINGS = [("ctrl+s", "submit", "Submit"), ("ctrl+q", "quit", "Quit")]

    def __init__(self, cfg: Config, cwd: Path) -> None:
        super().__init__()
        self.cfg, self.cwd = cfg, cwd
        self.sub_title = str(cwd)
        self.ready: tuple[Job, Machine, Launcher] | None = None

    def compose(self) -> ComposeResult:
        machine = self.cfg.machine()
        d = self.cfg.defaults
        gpus = [("none", NO_GPU), *((f"{i}: {name}", i) for i, name in machine.gpus.items())]
        try:
            groups = pueue.groups()
        except QlaneError as e:
            groups = []
            self.notify(str(e), severity="error", timeout=15)
        yield Header()
        with VerticalScroll():
            yield Label("Command")
            yield Input(placeholder="python script.py --seed 1", id="command")
            with Horizontal(classes="row"):
                yield from self._field("Launcher", Select(
                    [(f"{x.name} ({x.type})", x.name) for x in self.cfg.launchers.values()],
                    value=self.cfg.launcher(None, machine).name, allow_blank=False, id="launcher"))
                yield from self._field("GPU", Select(gpus, value=NO_GPU, allow_blank=False, id="gpu"))
                yield from self._field("Group", Select([("automatic", AUTO), *((g, g) for g in groups)],
                                                       value=AUTO, allow_blank=False, id="group"))
            with Horizontal(classes="row"):
                yield from self._field(f"Threads (max {machine.max_threads})",
                                       Input(str(d.get("threads", 1)), type="integer", id="threads"))
                yield from self._field(f"Memory (max {machine.max_memory})",
                                       Input(str(d.get("memory", "4G")), id="memory"))
                yield from self._field("Label", Input(placeholder="from the command", id="label"))
            yield Static("", id="preview", markup=False)
            yield Static("", id="message", markup=False)
            yield Button("Submit", variant="primary", id="submit", disabled=True)
        yield Footer()

    @staticmethod
    def _field(label: str, widget: Input | Select) -> ComposeResult:
        with Vertical(classes="field"):
            yield Label(label)
            yield widget

    def on_mount(self) -> None:
        self.query_one("#command", Input).focus()
        self.refresh_preview()

    @on(Input.Changed)
    @on(Select.Changed)
    def refresh_preview(self) -> None:
        box = self.query_one("#preview", Static)
        self.ready = None
        text = self.query_one("#command", Input).value
        error = False
        if not text.strip():
            shown = "Type a command to see exactly what will be queued."
        else:
            try:
                candidate = self._job(text)
                shown = preview(*candidate)               # raises if the job breaks a limit
                self.ready = candidate
            except (QlaneError, ValueError) as e:      # ValueError: unbalanced quotes, empty number
                shown, error = str(e), True
        box.update(shown)
        box.set_class(error, "error")
        self.query_one("#submit", Button).disabled = self.ready is None

    def _job(self, text: str) -> tuple[Job, Machine, Launcher]:
        def value(name: str) -> str:
            return self.query_one(f"#{name}", Input).value.strip()

        def choice(name: str) -> str:
            return str(self.query_one(f"#{name}", Select).value)

        machine = self.cfg.machine()
        if not value("threads"):
            raise QlaneError("enter the number of threads")
        if not value("memory"):
            raise QlaneError("enter the memory, for example 8G")
        gpu, group = choice("gpu"), choice("group")
        job = make_job(self.cfg, self.cwd, tuple(shlex.split(text)), threads=int(value("threads")),
                       memory=value("memory"), gpu=None if gpu == NO_GPU else gpu,
                       wait_vram=machine.wait_vram.get(gpu, 0),
                       group=None if group == AUTO else group, label=value("label") or None)
        return job, machine, self.cfg.launcher(choice("launcher"), machine)

    @on(Button.Pressed, "#submit")
    @on(Input.Submitted)
    def action_submit(self) -> None:
        if self.ready is None:
            return
        job, machine, launcher = self.ready
        message = self.query_one("#message", Static)
        try:
            task_id = pueue.submit(job, machine, build(job, machine, launcher))
        except QlaneError as e:
            message.update(f"Not queued: {e}")
            return
        message.update(f"Queued task {task_id} in {pueue.group_for(job, machine)}: {job.label}\n"
                       f"follow: pueue follow {task_id}    cancel: qlane cancel {task_id}")
        self.refresh_preview()                           # a new job gets a new unit name
