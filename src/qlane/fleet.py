"""pueue as a RunFleet backend: `backend = "pueue"` on a host shows its queue next to Slurm clusters.

Loaded by RunFleet through the entry point `runfleet.collectors`; nothing else in qlane imports it. It only needs
`pueue` on the host, not qlane, and shows every pueue task. For tasks queued by qlane it also knows the limits, the
GPU and the container.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any

from runfleet.backends.base import (
    ActionPlan,
    ActionSpec,
    Cadence,
    CollectorOutput,
    HostContext,
    MonitorView,
    SchedulerCollector,
)
from runfleet.backends.common import StatInfo, log_idle_hint, parse_stat_lines, section_error, with_stat
from runfleet.config import HostConfig
from runfleet.errors import ActionError
from runfleet.models import (
    GPU,
    ActionResult,
    Capabilities,
    ErrorKind,
    HostError,
    Job,
    JobDetail,
    JobGpuUsage,
    JobKey,
    JobKind,
    JobState,
    LogRef,
    NodeAlloc,
    ResourceAlloc,
    StateGroup,
)
from runfleet.probe.section import Section, SectionResult
from runfleet.util.shell import guarded_logstat

from qlane.launchers import describe

# First line: pueue's data directory (task_logs/<id>.log is there). Then the status, whose exit code is the section's.
STATUS_CMD = r"""d=$(sed -n 's/^  pueue_directory: *//p' "${XDG_CONFIG_HOME:-$HOME/.config}/pueue/pueue.yml" \
  2>/dev/null | tr -d "\"'")
case "$d" in ""|null) d="${XDG_DATA_HOME:-$HOME/.local/share}/pueue" ;; "~"/*) d="$HOME/${d#??}" ;; esac
printf '%s\n' "$d"; pueue status --json"""
MAX_LOGS = 64
LABELS = {"queue.cancel": "Cancel", "queue.requeue": "Run again"}


def _time(value: object) -> datetime | None:
    return datetime.fromisoformat(value) if isinstance(value, str) else None


def _outcome(result: object) -> tuple[JobState, str, int | None, tuple[str, ...]]:
    """pueue's task result -> state, raw state, exit code, hints"""
    if result == "Success":
        return JobState.COMPLETED, "success", 0, ()
    if isinstance(result, dict) and "Failed" in result:
        code = int(result["Failed"])
        if code == 143:
            return JobState.CANCELLED, "stopped (SIGTERM)", code, ("stopped",)
        hint = ("exit 137: killed, often out of memory",) if code == 137 else ()
        return JobState.FAILED, f"exit {code}", code, hint
    if result == "Killed":                  # pueue says this for its own kill and for any other signal
        return JobState.FAILED, "killed", None, ("killed: cancelled or out of memory",)
    if result == "DependencyFailed":
        return JobState.FAILED, "dependency failed", None, ("not run: a task it waits for failed",)
    if isinstance(result, dict) and "FailedToSpawn" in result:
        return JobState.FAILED, "could not start", None, (f"could not start: {result['FailedToSpawn']}"[:120],)
    return JobState.FAILED, str(result).lower(), None, ()


def parse_status(text: str, *, host: str, user: str, now: datetime) -> dict[str, Job]:
    """Raises ValueError, KeyError or TypeError on output this version of pueue does not explain."""
    directory, _, body = text.partition("\n")
    data = json.loads(body)
    tasks: dict[str, Any] = data["tasks"]
    return {k: _job(t, directory, tasks, data["groups"], host=host, user=user, now=now) for k, t in tasks.items()}


def _unfinished(tasks: Mapping[str, Any], task_id: int) -> bool:
    task = tasks.get(str(task_id))
    return task is not None and "Done" not in task["status"]


def _job(t: Mapping[str, Any], directory: str, tasks: Mapping[str, Any], groups: Mapping[str, Any], *, host: str,
         user: str, now: datetime) -> Job:
    name, info = next(iter(t["status"].items())) if isinstance(t["status"], dict) else (t["status"], {})
    tid, info = str(t["id"]), info or {}
    code: int | None = None
    reason: str | None = None
    hints: tuple[str, ...] = ()
    start, end = _time(info.get("start")), _time(info.get("end"))
    if name == "Done":
        state, raw, code, hints = _outcome(info["result"])
    elif name in ("Running", "Paused"):
        state, raw = (JobState.RUNNING, "running") if name == "Running" else (JobState.SUSPENDED, "paused")
    else:
        state, raw = JobState.PENDING, name.lower()
        if any(_unfinished(tasks, d) for d in t.get("dependencies", ())):
            reason = "Dependency"
        elif groups.get(t["group"], {}).get("status") == "Paused":
            hints = (f"group {t['group']} is paused",)
    known = describe(t["command"])
    nodes = (NodeAlloc(host, None, None, (int(known.gpu),), None),) if known.gpu and known.gpu.isdigit() else ()
    logs = (LogRef("stdout", f"{directory}/task_logs/{tid}.log", merged=True, source="template"),) if start else ()
    return Job(
        key=JobKey(host, tid), kind=JobKind.QUEUE, name=t.get("label") or known.command, user=user, state=state,
        raw_state=raw, job_id_raw=tid, reason=reason, held=name == "Stashed",
        submit_time=_time(info.get("enqueued_at")) or _time(t.get("created_at")), start_time=start, end_time=end,
        elapsed=(end or now) - start if start else None, exit_code=code, partition=t["group"],
        alloc=ResourceAlloc(1, known.threads, known.memory.mib * 1024**2 if known.memory else None, len(nodes), None,
                            {}, nodes),
        workdir=t["path"], command=known.command, logs=logs, hints=hints, source="queue", observed_at=now,
        # Not the task's `envs`: pueue keeps the submitting shell's whole environment there, API keys included.
        raw={"Group": t["group"], "Status": raw, "FullCommand": t["command"], "Container": known.container or "",
             "Dependencies": ",".join(map(str, t.get("dependencies", ()))), "Priority": str(t.get("priority", 0))})


def _usage(job: Job, gpus: Sequence[GPU], at: datetime | None) -> JobGpuUsage | None:
    held = {i for n in job.alloc.per_node for i in n.gpu_indices}
    found = next((g for g in gpus if g.index in held), None)
    if found is None or job.state is not JobState.RUNNING:
        return None
    return JobGpuUsage("nvidia-smi", 1, found.util_pct, found.util_pct, found.util_pct, found.mem_used_mib,
                       found.mem_total_mib, at, "whole GPU, other processes included")


def _script(action_id: str, job: Job) -> str:
    tid, container = str(int(job.job_id_raw)), job.raw.get("Container")
    if action_id == "queue.requeue":
        return f"pueue restart --in-place {tid}"
    if job.state.group is StateGroup.QUEUED:
        return f"pueue remove {tid}"
    if container:           # killing the docker client would leave the container running
        wake = f"pueue start {tid} && " if job.state is JobState.SUSPENDED else ""
        return f"{wake}docker stop --time 10 {shlex.quote(container)} 2>/dev/null || pueue kill {tid}"
    return f"pueue kill {tid}"


def _refusal(action_id: str, job: Job, ctx: HostContext) -> str | None:
    if job.kind is not JobKind.QUEUE or job.key.host != ctx.host.name:
        return "not a queue entry of this host"
    if action_id == "queue.cancel" and job.state.is_terminal:
        return "already ended"
    if action_id == "queue.requeue" and not job.state.is_terminal:
        return "has not ended"
    return None


class PueueCollector(SchedulerCollector):
    name = "pueue"
    job_section = "pueue.status"
    wake_groups = frozenset({"pueue.status"})

    def __init__(self, host: HostConfig) -> None:
        super().__init__(host)
        self._jobs: dict[str, Job] | None = None
        self._stats: dict[str, StatInfo] = {}

    @classmethod
    def applicable(cls, caps: Capabilities, host: HostConfig) -> bool:
        return host.backend == cls.name

    def cadences(self, ctx: HostContext) -> list[Cadence]:
        return [Cadence("pueue.status", 5.0, floor=2.0, focused_factor=0.5),
                Cadence("pueue.logstat", 30.0, floor=30.0)]

    def sections(self, due: frozenset[str], ctx: HostContext) -> list[Section]:
        out = [Section("pueue.status", STATUS_CMD, timeout=10, requires=("pueue",))] if "pueue.status" in due else []
        if "pueue.logstat" in due:
            out += self._logstat(j for j in (self._jobs or {}).values() if j.state.group is StateGroup.ACTIVE)
        return out

    @staticmethod
    def _logstat(jobs: Any) -> list[Section]:
        paths = [r.path for j in jobs for r in j.logs if r.path and r.path.startswith("/")][:MAX_LOGS]
        if not paths:
            return []
        cmd = guarded_logstat(" ".join(map(shlex.quote, paths)))
        return [Section("pueue.logstat", cmd, timeout=5, requires=("stat",), advisory=True, late=True)]

    def ingest(self, results: Mapping[str, SectionResult], ctx: HostContext, monitors: MonitorView) -> CollectorOutput:
        errors: list[HostError] = []
        for r in results.values():
            if not r.name.startswith("pueue."):
                continue
            if error := section_error(r, ctx.now):
                errors.append(error)
            elif r.name == "pueue.logstat":
                self._stats = parse_stat_lines(r.stdout)
            elif r.name == "pueue.status":
                try:
                    self._jobs = parse_status(r.stdout, host=ctx.host.name, user=ctx.caps.remote_user, now=ctx.now)
                except (ValueError, KeyError, TypeError, AttributeError) as e:
                    errors.append(HostError(ErrorKind.PARSE, "could not read pueue's status (another version?)",
                                            f"{type(e).__name__}: {e}"[:400], r.name, ctx.now))
        if self._jobs is None:
            return CollectorOutput(errors=tuple(errors))
        jobs = {k: self._fresh(j, ctx, monitors) for k, j in self._jobs.items()}
        return CollectorOutput(jobs=jobs, errors=tuple(errors))

    def _fresh(self, job: Job, ctx: HostContext, monitors: MonitorView) -> Job:
        logs = tuple(with_stat(r, self._stats) for r in job.logs)
        hint = log_idle_hint(logs[0].mtime, ctx.now, ctx.general.stall_after) \
            if logs and job.state is JobState.RUNNING else None
        return replace(job, logs=logs, gpu=_usage(job, monitors.gpus, monitors.gpus_at),
                       hints=(*job.hints, hint) if hint else job.hints)

    def detail_sections(self, job: Job, ctx: HostContext) -> list[Section]:
        return self._logstat([job])

    def ingest_detail(self, job: Job, results: Mapping[str, SectionResult], ctx: HostContext) -> JobDetail:
        r = results.get("pueue.logstat")
        stats = parse_stat_lines(r.stdout) if r is not None and r.ok else self._stats
        logs = tuple(with_stat(ref, stats) for ref in job.logs)
        fields = {k: v for k, v in job.raw.items() if v}
        return JobDetail(job=replace(job, logs=logs), fields=fields, per_node=job.alloc.per_node, steps=(), logs=logs,
                         gpu=job.gpu, procs=(), procs_note="pueue does not list a job's processes", env={},
                         explanation=(job.raw_state, *job.hints) if job.state.is_terminal else (), fetched_at=ctx.now)

    def shell_command(self, job: Job | None, ctx: HostContext, node: str | None = None) -> str | None:
        if job is None or not job.workdir or not job.workdir.startswith("/"):
            return None
        return f'cd {shlex.quote(job.workdir)} 2>/dev/null || cd; exec "$SHELL" -l'

    def actions(self, jobs: Sequence[Job], ctx: HostContext) -> list[ActionSpec]:
        def disabled(action_id: str) -> str | None:
            if ctx.general.readonly:
                return "read-only mode"
            reasons = [_refusal(action_id, j, ctx) for j in jobs]
            return None if None in reasons else next(iter(reasons), "nothing selected")
        return [ActionSpec(id=i, label=label, mutating=True, confirm=True, disabled_reason=disabled(i))
                for i, label in LABELS.items()]

    def plan_action(self, action_id: str, jobs: Sequence[Job], params: Mapping[str, object],
                    ctx: HostContext) -> ActionPlan:
        if action_id not in LABELS:
            raise ActionError(f"unknown action {action_id!r}")
        reasons = [(j, _refusal(action_id, j, ctx)) for j in jobs]
        targets = [j for j, reason in reasons if reason is None]
        if not targets:
            raise ActionError(next((r for _, r in reasons if r), "nothing selected"))
        verb = action_id.split(".")[1]
        scripts = [_script(action_id, j) for j in targets]
        notes = ["the previous log is replaced"] if action_id == "queue.requeue" else []
        what = f"task {targets[0].job_id_raw}" if len(targets) == 1 else f"{len(targets)} tasks"
        return ActionPlan(
            spec=next(s for s in self.actions(jobs, ctx) if s.id == action_id), host=ctx.host.name,
            targets=tuple(j.key for j in targets), skipped=tuple((j.key, r) for j, r in reasons if r), params={},
            sections=tuple(Section(f"pueue.{verb}.{j.job_id_raw}", s, timeout=30, requires=("pueue",))
                           for j, s in zip(targets, scripts, strict=True)),
            preview="\n".join(scripts), confirm_title=f"{LABELS[action_id]}: {what} on {ctx.host.name}?",
            confirm_body="\n".join([*(f"{j.job_id_raw}  {j.name} · {j.raw_state}" for j in targets), *notes]))

    def interpret_action(self, plan: ActionPlan, results: Mapping[str, SectionResult],
                         ctx: HostContext) -> list[ActionResult]:
        out = []
        for key, section in zip(plan.targets, plan.sections, strict=True):
            r = results.get(section.name)
            if r is None:
                out.append(ActionResult(plan.spec.id, key, False, "not run"))
                continue
            text = (r.stdout if r.rc == 0 else r.stderr or r.stdout).strip()
            out.append(ActionResult(plan.spec.id, key, r.rc == 0, (text.splitlines() or ["done"])[0][:120], rc=r.rc,
                                    stdout=r.stdout, stderr=r.stderr))
        return out
