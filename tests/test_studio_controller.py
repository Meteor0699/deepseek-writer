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


def test_control_point_actually_waits_for_resume() -> None:
    controller = StudioTaskController()
    entered = threading.Event()
    approach_boundary = threading.Event()
    passed_boundary = threading.Event()

    def task(context: TaskContext) -> None:
        entered.set()
        approach_boundary.wait(timeout=3)
        context.control_point("pipeline stage boundary", 50)
        passed_boundary.set()

    handle = controller.submit(task)
    assert entered.wait(timeout=3)
    controller.pause(handle.task_id)
    approach_boundary.set()

    assert not passed_boundary.wait(timeout=0.1)
    assert not handle.future.done()
    controller.resume(handle.task_id)
    assert passed_boundary.wait(timeout=3)
    handle.future.result(timeout=3)
    controller.shutdown()


def test_cancel_emits_immediate_request_then_cancels_at_control_point() -> None:
    controller = StudioTaskController()
    events: list[TaskEvent] = []
    entered = threading.Event()
    approach_boundary = threading.Event()
    controller.add_listener(events.append)

    def task(context: TaskContext) -> None:
        entered.set()
        approach_boundary.wait(timeout=3)
        context.control_point("next stage")

    handle = controller.submit(task)
    assert entered.wait(timeout=3)
    controller.cancel(handle.task_id)

    assert events[-1].status == TaskStatus.CANCELLING
    assert "当前模型请求结束后停止" in events[-1].message
    approach_boundary.set()
    with pytest.raises(TaskCancelled):
        handle.future.result(timeout=3)
    assert events[-1].status == TaskStatus.CANCELLED
    controller.shutdown()
