from __future__ import annotations

import threading

import pytest

from deepseek_writer.services.controller import (
    StudioTaskController,
    TaskCancelled,
    TaskContext,
    TaskEvent,
    TaskStatus,
)


def test_controller_runs_task_and_emits_progress() -> None:
    controller = StudioTaskController()
    events: list[TaskEvent] = []
    controller.add_listener(events.append)

    handle = controller.submit(lambda context: (context.checkpoint("阶段一", 50), "done")[1])

    assert handle.future.result(timeout=3) == "done"
    assert [event.status for event in events] == [
        TaskStatus.RUNNING,
        TaskStatus.RUNNING,
        TaskStatus.COMPLETED,
    ]
    controller.shutdown()


def test_controller_pause_resume_and_cancel_are_cooperative() -> None:
    controller = StudioTaskController()
    entered = threading.Event()
    continue_stage = threading.Event()

    def task(context: TaskContext) -> None:
        entered.set()
        continue_stage.wait(timeout=3)
        context.checkpoint("第二阶段", 50)

    handle = controller.submit(task)
    assert entered.wait(timeout=3)
    controller.pause(handle.task_id)
    continue_stage.set()
    controller.cancel(handle.task_id)

    with pytest.raises(TaskCancelled):
        handle.future.result(timeout=3)
    controller.shutdown()
