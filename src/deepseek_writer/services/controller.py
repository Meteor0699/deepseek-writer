from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Generic, TypeVar

T = TypeVar("T")


class TaskCancelled(RuntimeError):
    pass


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class TaskEvent:
    task_id: str
    status: TaskStatus
    message: str
    progress: int


@dataclass
class _TaskControl:
    condition: threading.Condition = field(default_factory=threading.Condition)
    paused: bool = False
    cancelled: bool = False


class TaskContext:
    def __init__(
        self,
        task_id: str,
        control: _TaskControl,
        emit: Callable[[TaskEvent], None],
    ) -> None:
        self.task_id = task_id
        self._control = control
        self._emit = emit

    def _wait_until_runnable(self) -> None:
        with self._control.condition:
            while self._control.paused and not self._control.cancelled:
                self._control.condition.wait()
            if self._control.cancelled:
                raise TaskCancelled("Task was cancelled")

    def checkpoint(self, message: str, progress: int) -> None:
        self._wait_until_runnable()
        self._emit(TaskEvent(self.task_id, TaskStatus.RUNNING, message, max(0, min(progress, 100))))

    def control_point(self, message: str, progress: int = 0) -> None:
        """Pause or cancel safely at a workflow boundary, then relay its progress message."""

        self.checkpoint(message, progress)

    def log(self, message: str, progress: int = 0) -> None:
        self._emit(TaskEvent(self.task_id, TaskStatus.RUNNING, message, max(0, min(progress, 100))))


class TaskHandle(Generic[T]):
    def __init__(self, task_id: str, future: Future[T]) -> None:
        self.task_id = task_id
        self.future = future


class StudioTaskController:
    """Runs one cooperative studio task without blocking the Qt event loop."""

    def __init__(self, max_workers: int = 1) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="dswriter-studio")
        self._controls: dict[str, _TaskControl] = {}
        self._listeners: list[Callable[[TaskEvent], None]] = []
        self._lock = threading.Lock()

    def add_listener(self, listener: Callable[[TaskEvent], None]) -> None:
        with self._lock:
            self._listeners.append(listener)

    def _emit(self, event: TaskEvent) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            listener(event)

    def submit(self, task: Callable[[TaskContext], T]) -> TaskHandle[T]:
        task_id = str(uuid.uuid4())
        control = _TaskControl()
        self._controls[task_id] = control

        def execute() -> T:
            self._emit(TaskEvent(task_id, TaskStatus.RUNNING, "任务开始", 0))
            context = TaskContext(task_id, control, self._emit)
            try:
                result = task(context)
            except TaskCancelled:
                self._emit(TaskEvent(task_id, TaskStatus.CANCELLED, "任务已取消", 0))
                raise
            except Exception:
                self._emit(TaskEvent(task_id, TaskStatus.FAILED, "任务失败，请查看安全日志", 0))
                raise
            self._emit(TaskEvent(task_id, TaskStatus.COMPLETED, "任务完成", 100))
            return result

        return TaskHandle(task_id, self._executor.submit(execute))

    def pause(self, task_id: str) -> None:
        control = self._controls[task_id]
        with control.condition:
            if control.cancelled:
                return
            control.paused = True
        self._emit(TaskEvent(task_id, TaskStatus.PAUSED, "任务将在当前阶段结束后暂停", 0))

    def resume(self, task_id: str) -> None:
        control = self._controls[task_id]
        with control.condition:
            if control.cancelled:
                return
            control.paused = False
            control.condition.notify_all()
        self._emit(TaskEvent(task_id, TaskStatus.RUNNING, "任务继续", 0))

    def cancel(self, task_id: str) -> None:
        control = self._controls[task_id]
        with control.condition:
            control.cancelled = True
            control.paused = False
            control.condition.notify_all()
        self._emit(TaskEvent(task_id, TaskStatus.CANCELLING, "已请求取消；当前模型请求结束后停止", 0))

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
