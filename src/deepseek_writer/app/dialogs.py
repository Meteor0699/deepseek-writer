from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLineEdit,
    QPlainTextEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


@dataclass(frozen=True)
class NewProjectValues:
    title: str
    premise: str
    genre: str
    audience: str
    target_words: int


class NewProjectDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("新建小说项目")
        self.resize(520, 360)
        self.title_edit = QLineEdit()
        self.premise_edit = QPlainTextEdit()
        self.premise_edit.setPlaceholderText("输入故事创意、核心冲突和限制……")
        self.genre_edit = QLineEdit("悬疑")
        self.audience_edit = QLineEdit("网络小说读者")
        self.target_words = QSpinBox()
        self.target_words.setRange(1_000, 20_000_000)
        self.target_words.setValue(200_000)
        self.target_words.setSingleStep(10_000)
        form = QFormLayout()
        form.addRow("小说名", self.title_edit)
        form.addRow("创意与设定", self.premise_edit)
        form.addRow("类型", self.genre_edit)
        form.addRow("受众", self.audience_edit)
        form.addRow("目标字数", self.target_words)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def values(self) -> NewProjectValues:
        return NewProjectValues(
            title=self.title_edit.text().strip(),
            premise=self.premise_edit.toPlainText().strip(),
            genre=self.genre_edit.text().strip() or "未分类",
            audience=self.audience_edit.text().strip() or "通用",
            target_words=self.target_words.value(),
        )
