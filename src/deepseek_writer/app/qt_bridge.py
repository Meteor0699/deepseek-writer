from __future__ import annotations

from concurrent.futures import Future

from PySide6.QtCore import QObject, Signal

from ..services.api_configuration import ApiConfiguration, ApiConfigurationService, ConnectivityResult
from ..services.controller import StudioTaskController, TaskCancelled, TaskContext, TaskEvent, TaskHandle
from ..services.workflow import CreationWorkflow, WorkflowResult


class WorkflowBridge(QObject):
    event_received = Signal(object)
    workflow_completed = Signal(object)
    workflow_failed = Signal(str)

    def __init__(self, controller: StudioTaskController, workflow: CreationWorkflow) -> None:
        super().__init__()
        self.controller = controller
        self.workflow = workflow
        self.current: TaskHandle[WorkflowResult] | None = None
        controller.add_listener(self._relay_event)

    def _relay_event(self, event: TaskEvent) -> None:
        self.event_received.emit(event)

    def start(
        self,
        project_path: object,
        *,
        human_feedback: str | None = None,
        revision_source: object | None = None,
    ) -> str:
        from pathlib import Path

        if self.current is not None and not self.current.future.done():
            raise RuntimeError("A studio workflow is already running")
        path = Path(str(project_path))
        source = Path(str(revision_source)) if revision_source is not None else None
        self.current = self.controller.submit(
            lambda context: self.workflow.run(
                path,
                context,
                human_feedback=human_feedback,
                revision_source=source,
            )
        )
        self.current.future.add_done_callback(self._finished)
        return self.current.task_id

    def _finished(self, future: Future[WorkflowResult]) -> None:
        try:
            result = future.result()
        except TaskCancelled:
            return
        except Exception as exc:
            self.workflow_failed.emit(str(exc) if str(exc) else type(exc).__name__)
            return
        self.workflow_completed.emit(result)

    def pause(self) -> None:
        if self.current is not None and not self.current.future.done():
            self.controller.pause(self.current.task_id)

    def resume(self) -> None:
        if self.current is not None and not self.current.future.done():
            self.controller.resume(self.current.task_id)

    def cancel(self) -> None:
        if self.current is not None and not self.current.future.done():
            self.controller.cancel(self.current.task_id)


class ApiTestBridge(QObject):
    test_completed = Signal(object)
    test_failed = Signal(str)

    def __init__(self, controller: StudioTaskController, configuration: ApiConfigurationService) -> None:
        super().__init__()
        self.controller = controller
        self.configuration = configuration
        self.current: TaskHandle[ConnectivityResult] | None = None

    def start(self, configuration: ApiConfiguration, api_key: str | None) -> str:
        if self.current is not None and not self.current.future.done():
            raise RuntimeError("An API connectivity test is already running")

        def execute(context: TaskContext) -> ConnectivityResult:
            context.checkpoint("正在验证 DeepSeek API 和模型", 0)
            return self.configuration.test_connection(configuration, api_key)

        self.current = self.controller.submit(execute)
        self.current.future.add_done_callback(self._finished)
        return self.current.task_id

    def _finished(self, future: Future[ConnectivityResult]) -> None:
        try:
            result = future.result()
        except Exception as exc:
            self.test_failed.emit(str(exc) if str(exc) else type(exc).__name__)
            return
        self.test_completed.emit(result)
