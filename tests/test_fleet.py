import json
from datetime import UTC, datetime

import pytest

pytest.importorskip("runfleet")
from runfleet.models import JobState  # noqa: E402

from qlane import fleet  # noqa: E402

NOW = datetime(2026, 12, 26, 12, tzinfo=UTC)
T = "2026-12-26T11:00:00+00:00"


def task(i, status, **kw):
    return {"id": i, "created_at": T, "command": "echo hi", "path": "/w", "envs": {"API_KEY": "s3cret"},
            "group": "cpu", "label": None, "dependencies": [], "priority": 0, "status": status} | kw


def jobs(*tasks):
    body = json.dumps({"tasks": {str(t["id"]): t for t in tasks}, "groups": {"cpu": {"status": "Running"}}})
    return fleet.parse_status("/d\n" + body, host="h", user="u", now=NOW)


def done(result):
    return {"Done": {"enqueued_at": T, "start": T, "end": T, "result": result}}


@pytest.mark.parametrize(("result", "state"), [
    ("Success", JobState.COMPLETED), ({"Failed": 1}, JobState.FAILED), ({"Failed": 143}, JobState.CANCELLED),
    ("Killed", JobState.FAILED), ("DependencyFailed", JobState.FAILED), ("Errored", JobState.FAILED)])
def test_results(result, state):
    assert jobs(task(1, done(result)))["1"].state is state


def test_running_queued_and_no_environment():
    got = jobs(task(1, {"Running": {"enqueued_at": T, "start": T}}),
               task(2, {"Queued": {"enqueued_at": T}}, dependencies=[1]))
    assert got["1"].state is JobState.RUNNING and got["1"].logs[0].path == "/d/task_logs/1.log"
    assert got["2"].state is JobState.PENDING and got["2"].reason == "Dependency" and not got["2"].logs
    assert "s3cret" not in repr(got)


def test_cancel_scripts():
    box = "docker run --rm --init --name qlane-a-1 -w /workspace img x"
    got = jobs(task(1, {"Running": {"enqueued_at": T, "start": T}}, command=box), task(2, {"Queued": {}}))
    assert "docker stop --time 10 qlane-a-1" in fleet._script("queue.cancel", got["1"])
    assert fleet._script("queue.cancel", got["2"]) == "pueue remove 2"
