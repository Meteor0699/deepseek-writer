from __future__ import annotations

import os
from pathlib import Path
from typing import cast

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QCheckBox,
    QFileDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QLineEdit,
    QSplitter,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..client import ConfigurationError, redact_error
from ..services.api_configuration import (
    ApiConfiguration,
    ApiConfigurationError,
    ApiConfigurationService,
    ApiModelConfiguration,
    ConnectivityResult,
    default_api_config_path,
)
from ..project.repository import ProjectError, ProjectPaths, ProjectRepository
from ..state import load_chapter_state
from ..services.backup import backup_project, create_project_snapshot
from ..services.controller import StudioTaskController, TaskEvent, TaskStatus
from ..services.exporter import export_novel_docx
from ..services.review_data import ReviewSnapshot, load_review_snapshot
from ..services.workflow import CreationWorkflow, WorkflowBackend, WorkflowResult
from ..services.credentials import KeyringCredentialStore
from .dialogs import NewProjectDialog
from .qt_bridge import ApiTestBridge, WorkflowBridge


def _display_chapter_number(current_chapter: int, status: str) -> int:
    """Return the one-based chapter number currently visible to the user."""
    if status in {"writing", "review"}:
        return current_chapter + 1
    return max(1, current_chapter)


class MainWindow(QMainWindow):
    def __init__(
        self,
        projects_root: Path,
        exports_root: Path,
        *,
        backend: WorkflowBackend | None = None,
        api_configuration: ApiConfigurationService | None = None,
    ) -> None:
        super().__init__()
        self.setObjectName("deepseekWriterStudioMainWindow")
        self.setWindowTitle("DeepSeek Writer Studio")
        self.resize(1280, 820)
        self.repository = ProjectRepository(projects_root)
        self.api_configuration = api_configuration or ApiConfigurationService(
            default_api_config_path(),
            KeyringCredentialStore(),
        )
        self.exports_root = exports_root.resolve()
        self.exports_root.mkdir(parents=True, exist_ok=True)
        self.workflow = CreationWorkflow(self.repository, backend, self.api_configuration)
        self.controller = StudioTaskController(max_workers=1)
        self.bridge = WorkflowBridge(self.controller, self.workflow)
        self.bridge.event_received.connect(self._on_task_event)
        self.bridge.workflow_completed.connect(self._on_workflow_completed)
        self.bridge.workflow_failed.connect(self._on_workflow_failed)
        self.api_test_bridge = ApiTestBridge(self.controller, self.api_configuration)
        self.api_test_bridge.test_completed.connect(self._on_api_test_completed)
        self.api_test_bridge.test_failed.connect(self._on_api_test_failed)
        self.current_project_path: Path | None = None
        self.current_result: WorkflowResult | None = None
        self._build_ui()
        self.load_api_settings()
        self.refresh_projects()

    def _build_ui(self) -> None:
        root = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(self._build_navigation())
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_dashboard(), "创作")
        self.tabs.addTab(self._build_review(), "编辑审核")
        self.tabs.addTab(self._build_state(), "状态")
        self.tabs.addTab(self._build_settings(), "模型与 API")
        self.tabs.addTab(self._build_log(), "日志")
        root.addWidget(self.tabs)
        root.setStretchFactor(1, 1)
        root.setSizes([260, 1020])
        self.setCentralWidget(root)

    def _build_navigation(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.addWidget(QLabel("小说项目"))
        self.project_list = QListWidget()
        self.project_list.itemSelectionChanged.connect(self._select_project)
        layout.addWidget(self.project_list, 1)
        new_button = QPushButton("新建小说")
        new_button.clicked.connect(self.create_project)
        open_button = QPushButton("打开所选")
        open_button.clicked.connect(self._select_project)
        backup_button = QPushButton("备份项目")
        backup_button.clicked.connect(self.backup_current_project)
        snapshot_button = QPushButton("创建版本快照")
        snapshot_button.clicked.connect(self.snapshot_current_project)
        layout.addWidget(new_button)
        layout.addWidget(open_button)
        layout.addWidget(backup_button)
        layout.addWidget(snapshot_button)
        return widget

    def _build_dashboard(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        form = QFormLayout()
        self.project_title = QLabel("未选择项目")
        self.project_status = QLabel("-")
        self.current_chapter = QLabel("-")
        self.model_summary = QLabel("-")
        form.addRow("项目", self.project_title)
        form.addRow("状态", self.project_status)
        form.addRow("当前章节", self.current_chapter)
        form.addRow("模型", self.model_summary)
        layout.addLayout(form)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        layout.addWidget(self.progress)
        controls = QHBoxLayout()
        self.start_button = QPushButton("开始创作")
        self.pause_button = QPushButton("暂停")
        self.resume_button = QPushButton("继续")
        self.cancel_button = QPushButton("取消")
        self.start_button.clicked.connect(self.start_creation)
        self.pause_button.clicked.connect(self.bridge.pause)
        self.resume_button.clicked.connect(self.bridge.resume)
        self.cancel_button.clicked.connect(self.bridge.cancel)
        for button in (self.start_button, self.pause_button, self.resume_button, self.cancel_button):
            controls.addWidget(button)
        self._set_workflow_controls(None)
        layout.addLayout(controls)
        layout.addStretch(1)
        return widget

    def _build_review(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.chapter_editor = QPlainTextEdit()
        self.chapter_editor.setPlaceholderText("章节正文将在这里显示")
        self.review_tree = QTreeWidget()
        self.review_tree.setHeaderLabels(["审核项", "内容"])
        splitter.addWidget(self.chapter_editor)
        splitter.addWidget(self.review_tree)
        splitter.setSizes([700, 400])
        layout.addWidget(splitter, 1)
        layout.addWidget(QLabel("人工修改意见"))
        self.human_feedback_editor = QPlainTextEdit()
        self.human_feedback_editor.setObjectName("humanRevisionFeedback")
        self.human_feedback_editor.setPlaceholderText(
            "请输入希望写作模型执行的具体修改，例如：加强结尾钩子、修正人物动机，并保留第二场对话。"
        )
        self.human_feedback_editor.setMaximumHeight(120)
        layout.addWidget(self.human_feedback_editor)
        controls = QHBoxLayout()
        self.revise_button = QPushButton("按人工意见重新修改")
        self.revise_button.clicked.connect(self.start_revision)
        approve = QPushButton("人工通过")
        approve.clicked.connect(self.approve_current_chapter)
        self.approve_next_button = QPushButton("批准后生成下一章")
        self.approve_next_button.clicked.connect(self.approve_and_start_next_chapter)
        export = QPushButton("导出 Word")
        export.clicked.connect(self.export_current_project)
        controls.addWidget(self.revise_button)
        controls.addWidget(approve)
        controls.addWidget(self.approve_next_button)
        controls.addWidget(export)
        layout.addLayout(controls)
        return widget

    def _build_state(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        self.state_tree = QTreeWidget()
        self.state_tree.setHeaderLabels(["状态项", "内容"])
        layout.addWidget(self.state_tree)
        refresh = QPushButton("刷新状态")
        refresh.clicked.connect(self.refresh_state)
        layout.addWidget(refresh)
        return widget

    def _build_log(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        self.log_output = QPlainTextEdit()
        self.log_output.setReadOnly(True)
        layout.addWidget(self.log_output)
        return widget

    def _build_settings(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        form = QFormLayout()
        self.api_base_url_edit = QLineEdit()
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("输入 Key；已保存的密钥不会回填")
        self.api_key_reveal_button = QPushButton("显示 5 秒")
        self.api_key_reveal_button.clicked.connect(self.toggle_api_key_visibility)
        self._api_key_reveal_timer = QTimer(self)
        self._api_key_reveal_timer.setSingleShot(True)
        self._api_key_reveal_timer.setInterval(5_000)
        self._api_key_reveal_timer.timeout.connect(self.hide_api_key)
        key_widget = QWidget()
        key_layout = QHBoxLayout(key_widget)
        key_layout.setContentsMargins(0, 0, 0, 0)
        key_layout.addWidget(self.api_key_edit, 1)
        key_layout.addWidget(self.api_key_reveal_button)
        self.writer_model_edit = QLineEdit()
        self.review_model_edit = QLineEdit()
        self.evaluator_model_edit = QLineEdit()
        self.review_context_model_edit = QLineEdit()
        self.state_model_edit = QLineEdit()
        self.api_key_status = QLabel("未检查")
        self.api_connection_status = QLabel("尚未测试")
        self.session_only_radio = QRadioButton("仅本次使用")
        self.save_key_radio = QRadioButton("安全保存到本机")
        self.save_key_radio.setChecked(True)
        key_mode_widget = QWidget()
        key_mode_layout = QHBoxLayout(key_mode_widget)
        key_mode_layout.setContentsMargins(0, 0, 0, 0)
        key_mode_layout.addWidget(self.session_only_radio)
        key_mode_layout.addWidget(self.save_key_radio)
        self.cache_checkbox = QCheckBox("启用 stable prefix 缓存策略")
        self.deep_review_checkbox = QCheckBox("启用深度审核")
        self.revisions_spin = QSpinBox()
        self.revisions_spin.setRange(0, 5)
        form.addRow("API Base URL", self.api_base_url_edit)
        form.addRow("API Key", key_widget)
        form.addRow("密钥使用方式", key_mode_widget)
        form.addRow("凭据状态", self.api_key_status)
        form.addRow("连接状态", self.api_connection_status)
        form.addRow("写作模型", self.writer_model_edit)
        form.addRow("批评模型", self.review_model_edit)
        form.addRow("评估模型", self.evaluator_model_edit)
        form.addRow("审核上下文模型", self.review_context_model_edit)
        form.addRow("状态提取模型", self.state_model_edit)
        form.addRow("缓存", self.cache_checkbox)
        form.addRow("最大重写次数", self.revisions_spin)
        form.addRow("深度审核", self.deep_review_checkbox)
        layout.addLayout(form)
        save_button = QPushButton("保存设置")
        save_button.clicked.connect(self.save_project_settings)
        self.api_test_button = QPushButton("测试连接")
        self.api_test_button.clicked.connect(self.test_api_connection)
        delete_key_button = QPushButton("删除已保存 API Key")
        delete_key_button.clicked.connect(self.delete_api_key)
        controls = QHBoxLayout()
        controls.addWidget(save_button)
        controls.addWidget(self.api_test_button)
        controls.addWidget(delete_key_button)
        layout.addLayout(controls)
        layout.addStretch(1)
        return widget

    def log(self, message: str) -> None:
        self.log_output.appendPlainText(message)

    def refresh_projects(self) -> None:
        selected = self.current_project_path
        self.project_list.clear()
        for summary in self.repository.list_projects():
            chapter_number = _display_chapter_number(summary.current_chapter, summary.status)
            item = QListWidgetItem(f"{summary.title}\n{summary.status} · 第 {chapter_number} 章")
            item.setData(Qt.ItemDataRole.UserRole, str(summary.path))
            self.project_list.addItem(item)
            if selected is not None and summary.path == selected:
                self.project_list.setCurrentItem(item)

    def create_project(self) -> None:
        dialog = NewProjectDialog(self)
        if dialog.exec() != NewProjectDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        if not values.title or not values.premise:
            QMessageBox.warning(self, "无法创建", "小说名和创意不能为空。")
            return
        try:
            _, paths = self.repository.create(
                values.title,
                values.premise,
                genre=values.genre,
                audience=values.audience,
                target_words=values.target_words,
            )
        except ProjectError as exc:
            QMessageBox.warning(self, "无法创建", str(exc))
            return
        self.current_project_path = paths.root
        self.log(f"[studio] project created: {values.title}")
        self.refresh_projects()
        self.load_current_project()

    def _select_project(self) -> None:
        item = self.project_list.currentItem()
        if item is None:
            return
        selected_path = Path(str(item.data(Qt.ItemDataRole.UserRole)))
        if self.current_project_path != selected_path:
            self.current_result = None
        self.current_project_path = selected_path
        self.load_current_project()

    def load_current_project(self) -> None:
        if self.current_project_path is None:
            return
        try:
            project = self.repository.load(self.current_project_path)
        except ProjectError as exc:
            self.log(f"[studio] {exc}")
            return
        self.project_title.setText(project.title)
        self.project_status.setText(project.status)
        self.current_chapter.setText(str(_display_chapter_number(project.current_chapter, project.status)))
        if self.current_result is None and project.status == "review":
            self.current_result = self.workflow.recover_review_result(self.current_project_path)
            if self.current_result is not None:
                self.load_review(self.current_result.report_path)
        try:
            api_configuration = self.api_configuration.load()
        except ApiConfigurationError as exc:
            self.model_summary.setText("API 配置不可用")
            self.log(f"[studio] API settings unavailable: {exc}")
            return
        cache = "缓存开启" if api_configuration.cache_enabled else "缓存关闭"
        api_models = api_configuration.models
        self.model_summary.setText(f"写作 {api_models.writer} / 审核 {api_models.evaluator} / {cache}")
        self.refresh_state()

    def load_api_settings(self) -> None:
        try:
            configuration = self.api_configuration.load()
            has_saved_key = self.api_configuration.has_saved_api_key()
            has_session_key = self.api_configuration.has_session_api_key()
            has_any_key = has_saved_key or has_session_key or self.api_configuration.has_api_key()
        except ApiConfigurationError as exc:
            self.api_key_status.setText("配置不可用")
            self.log(f"[studio] API settings unavailable: {exc}")
            return
        self.api_base_url_edit.setText(configuration.base_url)
        self.writer_model_edit.setText(configuration.models.writer)
        self.review_model_edit.setText(configuration.models.critic)
        self.evaluator_model_edit.setText(configuration.models.evaluator)
        self.review_context_model_edit.setText(configuration.models.review_context_builder)
        self.state_model_edit.setText(configuration.models.state_extractor)
        self.cache_checkbox.setChecked(configuration.cache_enabled)
        self.revisions_spin.setValue(configuration.max_revisions)
        self.deep_review_checkbox.setChecked(configuration.deep_review_enabled)
        self.api_key_edit.clear()
        self.hide_api_key()
        if has_session_key:
            status = "当前会话已配置；关闭软件后失效"
        elif has_saved_key:
            status = "已安全保存到 Windows Credential Manager"
        elif has_any_key:
            status = "使用 DEEPSEEK_API_KEY 环境变量（CLI 兼容）"
        else:
            status = "未配置"
        self.api_key_status.setText(status)

    def toggle_api_key_visibility(self) -> None:
        if self.api_key_edit.echoMode() == QLineEdit.EchoMode.Password:
            self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Normal)
            self.api_key_reveal_button.setText("立即隐藏")
            self._api_key_reveal_timer.start()
            return
        self.hide_api_key()

    def hide_api_key(self) -> None:
        self._api_key_reveal_timer.stop()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_reveal_button.setText("显示 5 秒")

    def _configuration_from_form(self) -> ApiConfiguration:
        return ApiConfiguration(
            base_url=self.api_base_url_edit.text(),
            models=ApiModelConfiguration(
                writer=self.writer_model_edit.text(),
                critic=self.review_model_edit.text(),
                evaluator=self.evaluator_model_edit.text(),
                review_context_builder=self.review_context_model_edit.text(),
                state_extractor=self.state_model_edit.text(),
            ),
            cache_enabled=self.cache_checkbox.isChecked(),
            max_revisions=self.revisions_spin.value(),
            deep_review_enabled=self.deep_review_checkbox.isChecked(),
        )

    def save_project_settings(self) -> None:
        writer = self.writer_model_edit.text().strip()
        reviewer = self.review_model_edit.text().strip()
        evaluator = self.evaluator_model_edit.text().strip()
        review_context = self.review_context_model_edit.text().strip()
        state_model = self.state_model_edit.text().strip()
        if not all((writer, reviewer, evaluator, review_context, state_model)):
            QMessageBox.warning(self, "无法保存", "Base URL 和所有模型名称均不能为空。")
            return
        try:
            configuration = self._configuration_from_form()
            self.api_configuration.save(configuration)
            api_key = self.api_key_edit.text()
            if api_key:
                if self.session_only_radio.isChecked():
                    self.api_configuration.set_session_api_key(api_key)
                else:
                    self.api_configuration.set_api_key(api_key)
            if self.current_project_path is not None:
                project = self.repository.load(self.current_project_path)
                self.repository.save(
                    project.model_copy(
                        update={
                            "writing_model": writer,
                            "review_model": reviewer,
                            "cache_enabled": configuration.cache_enabled,
                            "max_revisions": configuration.max_revisions,
                        }
                    ),
                    self.current_project_path,
                )
        except (ApiConfigurationError, ProjectError) as exc:
            QMessageBox.warning(self, "无法保存", str(exc))
            return
        except ValueError:
            QMessageBox.warning(self, "无法保存", "API 配置值无效，请检查 Base URL 和模型名称。")
            return
        self.log("[studio] API configuration saved; credentials were not written to YAML")
        self.load_api_settings()
        if self.current_project_path is not None:
            self.load_current_project()

    def delete_api_key(self) -> None:
        decision = QMessageBox.question(
            self,
            "删除 API Key",
            "确定删除本机保存的 DeepSeek API Key 吗？\n删除后，生成任务将无法运行，直到重新输入密钥。",
        )
        if decision != QMessageBox.StandardButton.Yes:
            return
        try:
            self.api_configuration.delete_api_key()
        except ApiConfigurationError as exc:
            QMessageBox.warning(self, "删除失败", str(exc))
            return
        self.api_key_edit.clear()
        self.hide_api_key()
        self.load_api_settings()
        self.log("[studio] API credential deleted")

    def test_api_connection(self) -> None:
        try:
            configuration = self._configuration_from_form()
            api_key = self.api_key_edit.text().strip() or None
            task_id = self.api_test_bridge.start(configuration, api_key)
        except RuntimeError as exc:
            QMessageBox.information(self, "测试运行中", str(exc))
            return
        except ValueError:
            QMessageBox.warning(self, "无法测试", "API 配置值无效，请检查 Base URL 和模型名称。")
            return
        self.api_test_button.setEnabled(False)
        self.api_connection_status.setText("正在连接…")
        self.log(f"[studio] API connectivity test task={task_id} submitted")

    def _on_api_test_completed(self, result: object) -> None:
        self.api_test_button.setEnabled(True)
        if not isinstance(result, ConnectivityResult):
            return
        if result.success:
            actual_model = result.actual_model or "服务端未报告"
            self.api_connection_status.setText(f"连接成功 · 实际模型：{actual_model}")
            self.log("[studio] API connectivity and configured models verified")
            QMessageBox.information(self, "连接成功", f"连接成功\n实际模型：{actual_model}")
            return
        missing = ", ".join(result.missing_models)
        self.api_connection_status.setText(f"模型不存在：{missing}")
        self.log(f"[studio] API connected; unavailable configured models: {missing}")
        QMessageBox.warning(self, "模型不可用", f"{result.message}\n缺少：{missing}")

    def _on_api_test_failed(self, message: str) -> None:
        self.api_test_button.setEnabled(True)
        safe_message = redact_error(message, secrets=[self.api_key_edit.text()])
        self.api_connection_status.setText(safe_message)
        self.log(f"[studio] API connectivity test failed: {safe_message}")
        QMessageBox.warning(self, "连接失败", safe_message)

    def start_creation(self) -> None:
        self._submit_creation()

    def start_revision(self) -> None:
        if self.current_project_path is None or self.current_result is None:
            QMessageBox.information(self, "提示", "当前没有可修改的待审核章节。")
            return
        if self.current_result.candidate_path is None or not self.current_result.candidate_path.is_file():
            QMessageBox.warning(self, "无法修改", "当前待审核章节没有可用的正文候选。")
            return
        feedback = self.human_feedback_editor.toPlainText().strip()
        if not feedback:
            QMessageBox.information(self, "请输入意见", "请先填写人工修改意见，再开始重新修改。")
            self.human_feedback_editor.setFocus()
            return
        if len(feedback) > 20_000:
            QMessageBox.warning(self, "意见过长", "人工修改意见不能超过 20000 个字符。")
            return
        self._submit_creation(human_feedback=feedback, revision_source=self.current_result.candidate_path)

    def _submit_creation(
        self,
        *,
        human_feedback: str | None = None,
        revision_source: Path | None = None,
    ) -> None:
        if self.current_project_path is None:
            QMessageBox.information(self, "提示", "请先创建或选择项目。")
            return
        try:
            configuration = self.api_configuration.load()
            self.api_configuration.runtime_settings(configuration.models.writer)
        except (ApiConfigurationError, ConfigurationError, ValueError) as exc:
            QMessageBox.warning(self, "配置不可用", str(exc))
            self.tabs.setCurrentIndex(3)
            return
        try:
            task_id = self.bridge.start(
                self.current_project_path,
                human_feedback=human_feedback,
                revision_source=revision_source,
            )
        except RuntimeError as exc:
            QMessageBox.information(self, "任务运行中", str(exc))
            return
        self.progress.setValue(0)
        self._set_workflow_controls(TaskStatus.RUNNING)
        self.tabs.setCurrentIndex(3)
        self.log(f"[studio] task={task_id} submitted")

    def _set_workflow_controls(self, status: TaskStatus | None) -> None:
        running = status == TaskStatus.RUNNING
        paused = status == TaskStatus.PAUSED
        cancelling = status == TaskStatus.CANCELLING
        active = running or paused or cancelling
        self.start_button.setEnabled(not active)
        self.pause_button.setEnabled(running)
        self.resume_button.setEnabled(paused)
        self.cancel_button.setEnabled(running or paused)

    def _on_task_event(self, event: object) -> None:
        if not isinstance(event, TaskEvent):
            return
        if event.progress:
            self.progress.setValue(event.progress)
        self.log(f"[studio] {event.status}: {event.message}")
        current = self.bridge.current
        if current is None or event.task_id != current.task_id:
            return
        self._set_workflow_controls(event.status)
        if event.status in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED}:
            self.refresh_projects()

    def _on_workflow_completed(self, result: object) -> None:
        if not isinstance(result, WorkflowResult):
            return
        self.current_result = result
        self.progress.setValue(100)
        self.log(f"[studio] pipeline status={result.pipeline_status}")
        self.refresh_projects()
        self.load_current_project()
        self.load_review(result.report_path)
        self.human_feedback_editor.clear()
        self.tabs.setCurrentIndex(1)

    def _on_workflow_failed(self, message: str) -> None:
        self.log(f"[studio] workflow failed: {redact_error(message)}")
        self.refresh_projects()

    def load_review(self, report_path: Path) -> None:
        try:
            review = load_review_snapshot(report_path)
        except ValueError as exc:
            self.log(f"[studio] review unavailable: {exc}")
            return
        self.chapter_editor.setPlainText(review.chapter_text)
        self._populate_review_tree(review)

    def _populate_review_tree(self, review: ReviewSnapshot) -> None:
        self.review_tree.clear()
        score = QTreeWidgetItem(["总评分", "未报告" if review.score is None else f"{review.score:.2f}"])
        self.review_tree.addTopLevelItem(score)
        dimensions = QTreeWidgetItem(["维度评分", ""])
        for name, value in review.dimension_scores.items():
            dimensions.addChild(QTreeWidgetItem([name, f"{value:.2f}"]))
        self.review_tree.addTopLevelItem(dimensions)
        for label, issues in (("Critical", review.critical_issues), ("High", review.high_issues)):
            root = QTreeWidgetItem([label, str(len(issues))])
            for issue in issues:
                root.addChild(QTreeWidgetItem([issue.dimension or "other", issue.message]))
            self.review_tree.addTopLevelItem(root)
        suggestions = QTreeWidgetItem(["修改建议", str(len(review.suggestions))])
        for item in review.suggestions:
            suggestions.addChild(QTreeWidgetItem([item.priority, item.message]))
        self.review_tree.addTopLevelItem(suggestions)
        self.review_tree.expandAll()

    def refresh_state(self) -> None:
        self.state_tree.clear()
        if self.current_project_path is None:
            return
        try:
            state = load_chapter_state(ProjectPaths(self.current_project_path).state)
        except ValueError as exc:
            self.log(f"[studio] state unavailable: {exc}")
            return
        sections: list[tuple[str, object]] = [
            ("人物", state.character_profiles),
            ("关系", state.character_relationships),
            ("地点", state.locations),
            ("已知信息", state.character_known_information),
            ("未知信息", state.character_unknown_information),
            ("未回收伏笔", state.unresolved_foreshadows),
            ("已回收伏笔", state.resolved_foreshadows),
        ]
        for label, value in sections:
            root = QTreeWidgetItem([label, ""])
            if isinstance(value, dict):
                for key, detail in value.items():
                    root.addChild(QTreeWidgetItem([str(key), str(detail)]))
            else:
                for item in cast(list[str], value):
                    root.addChild(QTreeWidgetItem([str(item), ""]))
            self.state_tree.addTopLevelItem(root)
        self.state_tree.expandAll()

    def approve_current_chapter(self) -> None:
        self._approve_current_chapter()

    def _approve_current_chapter(self) -> bool:
        if self.current_project_path is None or self.current_result is None:
            if self.current_project_path is not None:
                try:
                    project = self.repository.load(self.current_project_path)
                except ProjectError:
                    project = None
                if project is not None and project.current_chapter > 0:
                    approved = self.current_project_path / "chapters" / f"chapter-{project.current_chapter:03d}.md"
                    if approved.is_file():
                        QMessageBox.information(
                            self,
                            "提示",
                            f"第 {project.current_chapter} 章已经人工通过，无需重复审批。",
                        )
                        return False
            QMessageBox.information(self, "提示", "当前没有等待人工审批的章节。")
            return False
        chapter_number = int(self.current_result.chapter_id.rsplit("-", 1)[1])
        try:
            output = self.workflow.approve_chapter(self.current_project_path, self.current_result)
        except ValueError as exc:
            QMessageBox.warning(self, "无法通过", str(exc))
            return False
        self.current_result = None
        self.log(f"[studio] human approved: {output.name}")
        self.refresh_projects()
        self.load_current_project()
        QMessageBox.information(
            self,
            "审核完成",
            f"第 {chapter_number} 章已人工通过，正文和小说状态均已保存。",
        )
        return True

    def approve_and_start_next_chapter(self) -> None:
        if self._approve_current_chapter():
            self.log("[studio] human approval complete; starting next chapter")
            self.start_creation()

    def export_current_project(self) -> None:
        if self.current_project_path is None:
            return
        project = self.repository.load(self.current_project_path)
        selected_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 Word 小说",
            str(self.exports_root / f"{project.title}.docx"),
            "Word 文档 (*.docx)",
        )
        if not selected_path:
            return
        output_path = Path(selected_path)
        if output_path.suffix.lower() != ".docx":
            output_path = Path(f"{output_path}.docx")
        try:
            output = export_novel_docx(
                self.repository,
                self.current_project_path,
                output_path,
            )
        except ValueError as exc:
            message = str(exc)
            if message == "No human-approved chapters are available for export":
                message = "尚无人工通过的章节。请先完成 AI 审核、状态提取并点击“人工通过”。"
            QMessageBox.warning(self, "导出失败", message)
            return
        self.log(f"[studio] exported: {output}")
        QMessageBox.information(self, "导出完成", f"Word 文档已保存到：\n{output}")

    def backup_current_project(self) -> None:
        if self.current_project_path is None:
            return
        try:
            output = backup_project(self.repository, self.current_project_path, self.exports_root / "backups")
        except ValueError as exc:
            QMessageBox.warning(self, "备份失败", str(exc))
            return
        self.log(f"[studio] backup: {output}")

    def snapshot_current_project(self) -> None:
        if self.current_project_path is None:
            return
        try:
            output = create_project_snapshot(self.repository, self.current_project_path)
        except ValueError as exc:
            QMessageBox.warning(self, "快照失败", str(exc))
            return
        self.log(f"[studio] snapshot: {output.name}")

    def closeEvent(self, event: object) -> None:  # noqa: N802
        self.api_key_edit.clear()
        self.api_configuration.clear_session_api_key()
        self.controller.shutdown()
        if hasattr(event, "accept"):
            event.accept()


def default_studio_root() -> Path:
    configured = os.getenv("DEEPSEEK_WRITER_STUDIO_HOME")
    if configured:
        return Path(configured).expanduser().resolve()
    return (Path.home() / "Documents" / "DeepSeek Writer Studio").resolve()
