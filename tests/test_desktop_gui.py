from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog, QLineEdit, QMessageBox
from PySide6.QtTest import QSignalSpy

from deepseek_writer.app.dialogs import NewProjectDialog
from deepseek_writer.app.main_window import MainWindow, default_studio_root
from deepseek_writer.services.api_configuration import ConnectivityResult
from deepseek_writer.services.controller import StudioTaskController, TaskEvent, TaskHandle, TaskStatus
from deepseek_writer.services.workflow import CreationWorkflow

from studio_helpers import MockStudioBackend, create_studio_project, mock_api_configuration


def application() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_main_window_imports_and_starts_offscreen(tmp_path: Path) -> None:
    app = application()
    window = MainWindow(
        tmp_path / "projects",
        tmp_path / "exports",
        backend=MockStudioBackend(),
        api_configuration=mock_api_configuration(tmp_path),
    )

    assert window.objectName() == "deepseekWriterStudioMainWindow"
    assert window.windowTitle() == "DeepSeek Writer Studio"
    assert window.tabs.count() == 5
    assert window.tabs.tabText(3) == "模型与 API"
    assert window.project_list.count() == 0
    assert window.api_key_edit.echoMode() == QLineEdit.EchoMode.Password
    assert window.human_feedback_editor.objectName() == "humanRevisionFeedback"
    assert window.revise_button.text() == "按人工意见重新修改"

    window.close()
    app.processEvents()


def test_human_revision_requires_feedback_and_submits_current_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = application()
    repository, project_path = create_studio_project(tmp_path)
    backend = MockStudioBackend()
    workflow = CreationWorkflow(repository, backend)
    controller = StudioTaskController()
    result = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)
    window = MainWindow(
        repository.root,
        tmp_path / "exports",
        backend=backend,
        api_configuration=mock_api_configuration(tmp_path),
    )
    window.current_project_path = project_path
    window.current_result = result
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda parent, title, message: messages.append((title, message)),
    )
    submitted: list[tuple[Path, str | None, object | None]] = []
    monkeypatch.setattr(
        window.bridge,
        "start",
        lambda path, **kwargs: submitted.append(
            (Path(path), kwargs.get("human_feedback"), kwargs.get("revision_source"))
        )
        or "task-human-revision",
    )

    window.start_revision()
    assert messages[-1] == ("请输入意见", "请先填写人工修改意见，再开始重新修改。")
    assert submitted == []

    window.human_feedback_editor.setPlainText("修正人物动机并保留结尾。")
    window.start_revision()

    assert submitted == [(project_path, "修正人物动机并保留结尾。", result.candidate_path)]
    assert "task-human-revision" in window.log_output.toPlainText()
    window.close()
    controller.shutdown()
    app.processEvents()


def test_chapter_numbers_are_one_based_in_the_interface(tmp_path: Path) -> None:
    app = application()
    window = MainWindow(
        tmp_path / "projects",
        tmp_path / "exports",
        backend=MockStudioBackend(),
        api_configuration=mock_api_configuration(tmp_path),
    )
    project, paths = window.repository.create("雨夜时钟", "旧车站时钟停在午夜。")
    window.current_project_path = paths.root

    window.refresh_projects()
    window.load_current_project()

    assert "第 1 章" in window.project_list.item(0).text()
    assert window.current_chapter.text() == "1"

    window.repository.save(project.model_copy(update={"status": "review"}), paths.root)
    window.refresh_projects()
    window.load_current_project()

    assert "第 1 章" in window.project_list.item(0).text()
    assert window.current_chapter.text() == "1"
    window.close()
    app.processEvents()


def test_api_key_visibility_is_explicit_and_returns_to_masked_mode(tmp_path: Path) -> None:
    app = application()
    window = MainWindow(
        tmp_path / "projects",
        tmp_path / "exports",
        backend=MockStudioBackend(),
        api_configuration=mock_api_configuration(tmp_path),
    )
    window.api_key_edit.setText("not-logged-secret")

    window.toggle_api_key_visibility()
    assert window.api_key_edit.echoMode() == QLineEdit.EchoMode.Normal
    assert window._api_key_reveal_timer.interval() == 5_000
    window.hide_api_key()
    assert window.api_key_edit.echoMode() == QLineEdit.EchoMode.Password

    window.close()
    app.processEvents()


def test_qt_bridge_relays_background_task_event(tmp_path: Path) -> None:
    app = application()
    window = MainWindow(
        tmp_path / "projects",
        tmp_path / "exports",
        backend=MockStudioBackend(),
        api_configuration=mock_api_configuration(tmp_path),
    )
    received: list[object] = []
    window.bridge.event_received.connect(received.append)
    event = TaskEvent("task-1", TaskStatus.RUNNING, "mock pipeline", 50)

    window.bridge._relay_event(event)
    app.processEvents()

    assert received == [event]
    window.close()


def test_new_project_dialog_returns_typed_values() -> None:
    app = application()
    dialog = NewProjectDialog()
    dialog.title_edit.setText("雨夜时钟")
    dialog.premise_edit.setPlainText("旧车站时钟停在午夜。")
    dialog.genre_edit.setText("悬疑")
    dialog.audience_edit.setText("成年读者")
    dialog.target_words.setValue(300_000)

    values = dialog.values()

    assert values.title == "雨夜时钟"
    assert values.premise == "旧车站时钟停在午夜。"
    assert values.target_words == 300_000
    dialog.close()
    app.processEvents()


def test_window_loads_and_saves_project_model_settings(tmp_path: Path) -> None:
    app = application()
    window = MainWindow(
        tmp_path / "projects",
        tmp_path / "exports",
        backend=MockStudioBackend(),
        api_configuration=mock_api_configuration(tmp_path),
    )
    _, paths = window.repository.create("雨夜时钟", "旧车站时钟停在午夜。")
    window.current_project_path = paths.root
    window.load_current_project()
    window.writer_model_edit.setText("flash-custom")
    window.review_model_edit.setText("pro-custom")
    window.evaluator_model_edit.setText("eval-custom")
    window.review_context_model_edit.setText("context-custom")
    window.state_model_edit.setText("state-custom")
    window.api_base_url_edit.setText("https://gateway.example.test")
    window.api_key_edit.setText("credential-only-secret")
    window.cache_checkbox.setChecked(False)
    window.revisions_spin.setValue(3)

    window.save_project_settings()

    saved = window.repository.load(paths.root)
    assert saved.writing_model == "flash-custom"
    assert saved.review_model == "pro-custom"
    assert saved.cache_enabled is False
    assert saved.max_revisions == 3
    api_configuration = window.api_configuration.load()
    assert api_configuration.base_url == "https://gateway.example.test"
    assert api_configuration.models.evaluator == "eval-custom"
    assert window.api_configuration.has_api_key() is True
    assert "credential-only-secret" not in window.api_configuration.path.read_text(encoding="utf-8")
    assert window.api_key_edit.text() == ""
    assert "credential-only-secret" not in window.log_output.toPlainText()
    assert list(tmp_path.rglob("*.sqlite")) == []
    window.close()
    app.processEvents()


def test_workflow_control_buttons_follow_task_status(tmp_path: Path) -> None:
    app = application()
    window = MainWindow(
        tmp_path / "projects",
        tmp_path / "exports",
        backend=MockStudioBackend(),
        api_configuration=mock_api_configuration(tmp_path),
    )
    future: Future[object] = Future()
    window.bridge.current = TaskHandle("workflow-task", future)

    window._on_task_event(TaskEvent("workflow-task", TaskStatus.RUNNING, "running", 10))
    assert window.pause_button.isEnabled()
    assert not window.resume_button.isEnabled()
    assert window.cancel_button.isEnabled()
    assert not window.start_button.isEnabled()

    window._on_task_event(TaskEvent("workflow-task", TaskStatus.PAUSED, "paused", 10))
    assert not window.pause_button.isEnabled()
    assert window.resume_button.isEnabled()
    assert window.cancel_button.isEnabled()

    window._on_task_event(TaskEvent("workflow-task", TaskStatus.CANCELLING, "cancelling", 10))
    assert not window.pause_button.isEnabled()
    assert not window.resume_button.isEnabled()
    assert not window.cancel_button.isEnabled()

    window._on_task_event(TaskEvent("workflow-task", TaskStatus.CANCELLED, "cancelled", 10))
    assert window.start_button.isEnabled()
    window.close()
    app.processEvents()


def test_session_only_save_never_persists_key(tmp_path: Path) -> None:
    app = application()
    api_configuration = mock_api_configuration(tmp_path, None)
    window = MainWindow(
        tmp_path / "projects",
        tmp_path / "exports",
        backend=MockStudioBackend(),
        api_configuration=api_configuration,
    )
    window.session_only_radio.setChecked(True)
    window.api_key_edit.setText("session-only-secret")

    window.save_project_settings()

    assert api_configuration.has_session_api_key() is True
    assert api_configuration.has_saved_api_key() is False
    assert window.api_key_edit.text() == ""
    assert "session-only-secret" not in api_configuration.path.read_text(encoding="utf-8")
    assert "session-only-secret" not in window.log_output.toPlainText()
    window.close()
    assert api_configuration.has_session_api_key() is False
    app.processEvents()


def test_delete_key_clears_saved_and_session_secrets_but_keeps_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = application()
    api_configuration = mock_api_configuration(tmp_path, "saved-secret")
    api_configuration.save(api_configuration.load())
    api_configuration.set_session_api_key("session-secret")
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    window = MainWindow(
        tmp_path / "projects",
        tmp_path / "exports",
        backend=MockStudioBackend(),
        api_configuration=api_configuration,
    )
    original_models = api_configuration.load().models

    window.delete_api_key()

    assert api_configuration.has_saved_api_key() is False
    assert api_configuration.has_session_api_key() is False
    assert api_configuration.load().models == original_models
    window.close()
    app.processEvents()


def test_api_connectivity_bridge_runs_mock_check_off_the_ui_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = application()
    api_configuration = mock_api_configuration(tmp_path)
    result = ConnectivityResult(
        success=True,
        message="verified",
        available_models=["writer-model"],
        missing_models=[],
    )
    captured: list[tuple[object, str | None]] = []

    def mock_test(configuration: object, api_key: str | None) -> ConnectivityResult:
        captured.append((configuration, api_key))
        return result

    monkeypatch.setattr(api_configuration, "test_connection", mock_test)
    monkeypatch.setattr(QMessageBox, "information", lambda *args: QMessageBox.StandardButton.Ok)
    window = MainWindow(
        tmp_path / "projects",
        tmp_path / "exports",
        backend=MockStudioBackend(),
        api_configuration=api_configuration,
    )
    received: list[object] = []
    window.api_test_bridge.test_completed.connect(received.append)
    signal_spy = QSignalSpy(window.api_test_bridge.test_completed)

    configuration = api_configuration.load()
    window.api_test_bridge.start(configuration, "current-form-key")
    assert window.api_test_bridge.current is not None
    window.api_test_bridge.current.future.result(timeout=5)
    if signal_spy.count() == 0:
        signal_spy.wait(5_000)
    app.processEvents()

    assert received == [result]
    assert captured == [(configuration, "current-form-key")]
    window.close()
    app.processEvents()


def test_connection_check_does_not_run_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = application()
    backend = MockStudioBackend()
    api_configuration = mock_api_configuration(tmp_path, None)
    result = ConnectivityResult(
        success=True,
        message="verified",
        available_models=["deepseek-v4-flash", "deepseek-v4-pro"],
        missing_models=[],
        actual_model="deepseek-v4-flash",
    )
    captured: list[tuple[object, str | None]] = []

    def mock_test(configuration: object, api_key: str | None) -> ConnectivityResult:
        captured.append((configuration, api_key))
        return result

    monkeypatch.setattr(api_configuration, "test_connection", mock_test)
    monkeypatch.setattr(QMessageBox, "information", lambda *args: QMessageBox.StandardButton.Ok)
    window = MainWindow(
        tmp_path / "projects",
        tmp_path / "exports",
        backend=backend,
        api_configuration=api_configuration,
    )
    window.api_base_url_edit.setText("https://unsaved.example.test")
    window.writer_model_edit.setText("unsaved-writer")
    window.api_key_edit.setText("unsaved-test-key")

    window.test_api_connection()
    assert window.api_test_bridge.current is not None
    window.api_test_bridge.current.future.result(timeout=5)
    app.processEvents()

    assert backend.generated == []
    assert backend.pipeline_calls == 0
    assert api_configuration.has_saved_api_key() is False
    assert len(captured) == 1
    tested_configuration, tested_key = captured[0]
    assert tested_configuration.base_url == "https://unsaved.example.test"
    assert tested_configuration.models.writer == "unsaved-writer"
    assert tested_key == "unsaved-test-key"
    window.close()
    app.processEvents()


def test_connection_failure_never_writes_key_to_gui_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = application()
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: QMessageBox.StandardButton.Ok)
    window = MainWindow(
        tmp_path / "projects",
        tmp_path / "exports",
        backend=MockStudioBackend(),
        api_configuration=mock_api_configuration(tmp_path, None),
    )
    secret = "arbitrary-test-secret"
    window.api_key_edit.setText(secret)

    window._on_api_test_failed(f"Authorization: Bearer {secret}; api_key={secret}")

    assert secret not in window.log_output.toPlainText()
    assert secret not in window.api_connection_status.text()
    window.close()
    app.processEvents()


def test_creation_without_any_key_stops_before_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = application()
    backend = MockStudioBackend()
    api_configuration = mock_api_configuration(tmp_path, None)
    window = MainWindow(
        tmp_path / "projects",
        tmp_path / "exports",
        backend=backend,
        api_configuration=api_configuration,
    )
    _, paths = window.repository.create("雨夜时钟", "旧车站时钟停在午夜。")
    window.current_project_path = paths.root
    messages: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, message: messages.append(message))

    window.start_creation()

    assert backend.generated == []
    assert backend.pipeline_calls == 0
    assert list((paths.root / "tasks").iterdir()) == []
    assert messages and "设置 → 模型与 API" in messages[0]
    window.close()
    app.processEvents()


def test_approve_then_generate_next_requires_successful_human_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = application()
    window = MainWindow(
        tmp_path / "projects",
        tmp_path / "exports",
        backend=MockStudioBackend(),
        api_configuration=mock_api_configuration(tmp_path),
    )
    started: list[bool] = []
    monkeypatch.setattr(window, "start_creation", lambda: started.append(True))
    monkeypatch.setattr(window, "_approve_current_chapter", lambda: False)

    window.approve_and_start_next_chapter()
    assert started == []

    monkeypatch.setattr(window, "_approve_current_chapter", lambda: True)
    window.approve_and_start_next_chapter()
    assert started == [True]
    window.close()
    app.processEvents()


def test_review_result_survives_project_list_refresh(tmp_path: Path) -> None:
    app = application()
    repository, project_path = create_studio_project(tmp_path)
    backend = MockStudioBackend()
    api_configuration = mock_api_configuration(tmp_path)
    workflow = CreationWorkflow(repository, backend)
    controller = StudioTaskController()
    result = controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)
    window = MainWindow(
        repository.root,
        tmp_path / "exports",
        backend=backend,
        api_configuration=api_configuration,
    )
    window.current_project_path = project_path
    window.current_result = result

    window.refresh_projects()

    assert window.current_result == result
    window.close()
    controller.shutdown()
    app.processEvents()


def test_reopened_review_can_be_approved_and_exported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = application()
    repository, project_path = create_studio_project(tmp_path)
    backend = MockStudioBackend()
    controller = StudioTaskController()
    workflow = CreationWorkflow(repository, backend)
    controller.submit(lambda context: workflow.run(project_path, context)).future.result(timeout=5)
    window = MainWindow(
        repository.root,
        tmp_path / "exports",
        backend=backend,
        api_configuration=mock_api_configuration(tmp_path),
    )
    information_messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda parent, title, message: information_messages.append((title, message)),
    )

    window.project_list.setCurrentRow(0)
    app.processEvents()

    assert window.current_result is not None
    assert "林夏在旧车站" in window.chapter_editor.toPlainText()
    assert window._approve_current_chapter() is True
    assert (project_path / "chapters" / "chapter-001.md").is_file()
    assert information_messages[-1] == ("审核完成", "第 1 章已人工通过，正文和小说状态均已保存。")

    assert window._approve_current_chapter() is False
    assert information_messages[-1] == ("提示", "第 1 章已经人工通过，无需重复审批。")

    selected_export = tmp_path / "chosen-location" / "自定义书名.docx"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *args: (str(selected_export), "Word 文档 (*.docx)"),
    )
    window.export_current_project()

    assert selected_export.is_file()
    assert not (tmp_path / "exports" / "雨夜时钟.docx").exists()
    assert information_messages[-1][0] == "导出完成"
    assert str(selected_export) in information_messages[-1][1]
    window.close()
    controller.shutdown()
    app.processEvents()


def test_word_export_dialog_cancel_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = application()
    repository, project_path = create_studio_project(tmp_path)
    (project_path / "chapters" / "chapter-001.md").write_text("已批准正文。", encoding="utf-8")
    window = MainWindow(
        repository.root,
        tmp_path / "exports",
        backend=MockStudioBackend(),
        api_configuration=mock_api_configuration(tmp_path),
    )
    window.current_project_path = project_path
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: ("", ""))

    window.export_current_project()

    assert list((tmp_path / "exports").glob("*.docx")) == []
    window.close()
    app.processEvents()


def test_default_studio_root_honors_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPSEEK_WRITER_STUDIO_HOME", str(tmp_path))

    assert default_studio_root() == tmp_path.resolve()
