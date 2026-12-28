"""Window-local presentation of desktop strings. Never translate scientific data."""
from __future__ import annotations

import re
from functools import lru_cache

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QTextBlockUserData, QTextCursor
from PySide6.QtWidgets import (
    QAbstractButton, QComboBox, QInputDialog, QLabel, QLineEdit, QPlainTextEdit,
    QTableWidget, QTabWidget, QTextEdit, QWidget,
)

from . import i18n_home, i18n_processing, i18n_progress, i18n_results, i18n_workflow

_CJK = re.compile(r"[\u3400-\u9fff]")
# Do not rewrite a path, file name or quoted JSON field embedded in UI copy.
_LITERAL = re.compile(
    r'(?:[A-Za-z]:[\\/]|\\\\)[^<>|\n\r，。；「」]+|'
    r'[\w./\\-]+\.(?:nc4?|csv|xlsx?|zip|json|md|ya?ml|tiff?|txt|parquet|h5|shp|pdf|docx?)\b|'
    r'"(?:[^"\\\n]|\\.)*"\s*(?=:)', re.I)
_ORIGINAL = int(Qt.ItemDataRole.UserRole) + 171


@lru_cache(maxsize=1)
def _catalog():
    direct, phrases, patterns = {}, {}, []
    for module in (i18n_progress, i18n_processing, i18n_workflow, i18n_results, i18n_home):
        direct.update(module.TEXT)
        phrases.update(module.PHRASES)
        patterns.extend((re.compile(rule), replacement) for rule, replacement in module.PATTERNS)
    fixed = {key: value for key, value in direct.items() if len(key) >= 4 and _CJK.search(key)}
    fixed.update(phrases)
    matcher = re.compile("|".join(map(re.escape, sorted(fixed, key=len, reverse=True))))
    return direct, patterns, fixed, matcher


def _sentence(text):
    if not _CJK.search(text):
        return text
    direct, patterns, fixed, matcher = _catalog()
    if text in direct:
        return direct[text]
    for pattern, replacement in patterns:
        text = pattern.sub(replacement, text)
        if not _CJK.search(text):
            break
    if _CJK.search(text):
        text = matcher.sub(lambda m: fixed[m[0]], text)
    return text.translate(str.maketrans({"：": ": ", "。": ". ", "，": ", ", "；": ". ",
                                       "（": " (", "）": ")", "、": ", ", "「": "“", "」": "”"})).rstrip()


def english(text):
    if not isinstance(text, str) or not _CJK.search(text):
        return text
    direct = _catalog()[0]
    if text in direct:
        return direct[text]
    if "\n" in text:
        return "\n".join(english(line) for line in text.split("\n"))
    event = i18n_progress.event(text)
    if event is not None:
        return event
    literals = []
    def protect(match):
        literals.append(match[0])
        return f"\ue000{len(literals)-1}\ue001"
    protected = _LITERAL.sub(protect, text)
    result = _sentence(protected)
    if literals:
        result = re.sub("\ue000([0-9]+)\ue001", lambda match: literals[int(match[1])], result)
    return result


class _ProgressLine(QTextBlockUserData):
    """Keep display-only progress separate from the raw JSON in the same view."""

    def __init__(self, source, prefix):
        super().__init__()
        self.source = source
        self.prefix = prefix


class Language:
    """Only display text changes. The controller belongs to one Window."""
    def __init__(self, settings=None):
        self.settings = settings
        self.en = settings is not None and settings.value("ui/language", "zh") == "en"

    def toggle(self):
        self.en = not self.en
        if self.settings is not None:
            self.settings.setValue("ui/language", "en" if self.en else "zh")
            self.settings.sync()

    def tr(self, source):
        return english(source) if self.en else source

    def choice(self, parent, title, label, options, index=0, editable=False):
        # Keep enum values stable for the existing workflow branches.
        names = [self.tr(item) for item in options]
        value, accepted = QInputDialog.getItem(parent, self.tr(title), self.tr(label), names, index, editable)
        return (options[names.index(value)] if accepted and value in names else value), accepted

    @staticmethod
    def source(widget, key, current):
        pair = widget.property("_ui_" + key)
        return pair[0] if pair and pair[1] == current else current

    def _display(self, widget, key, setter, value):
        shown = self.tr(value)
        prop = "_ui_" + key
        if shown != value:
            widget.setProperty(prop, [value, shown])
        elif widget.property(prop) is not None:
            widget.setProperty(prop, None)
        setter(shown)

    def text(self, widget, value):
        self._display(widget, "text", widget.setText, value)

    def tip(self, widget, value):
        self._display(widget, "toolTip", widget.setToolTip, value)

    def hint(self, widget, value):
        self._display(widget, "placeholderText", widget.setPlaceholderText, value)

    def plain(self, widget, value):
        widget.setProperty("_ui_prose", True)
        self._display(widget, "plain", widget.setPlainText, value)

    def append_progress(self, widget, message, prefix=""):
        widget.setProperty("_ui_progress", True)
        for line in message.split("\n"):
            widget.appendPlainText(prefix + self.tr(line))
            widget.document().lastBlock().setUserData(_ProgressLine(line, prefix))
            prefix = ""

    def _refresh_progress(self, widget):
        block = widget.document().firstBlock()
        while block.isValid():
            data = block.userData()
            if isinstance(data, _ProgressLine):
                text = data.prefix + self.tr(data.source)
                if block.text() != text:
                    cursor = QTextCursor(block)
                    cursor.movePosition(QTextCursor.MoveOperation.EndOfBlock, QTextCursor.MoveMode.KeepAnchor)
                    cursor.insertText(text)
            block = block.next()

    def status(self, bar, value):
        self._display(bar, "status", bar.showMessage, value)

    def combo(self, combo):
        # Only explicit, non-editable presentation lists. Never change UserRole.
        with QSignalBlocker(combo):
            for index in range(combo.count()):
                for extra, role in enumerate((Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole)):
                    current = combo.itemData(index, role)
                    if not current:
                        continue
                    original = combo.itemData(index, _ORIGINAL + extra)
                    if original is None:
                        if not self.en or not _CJK.search(current):
                            continue
                        original = current
                        combo.setItemData(index, original, _ORIGINAL + extra)
                    combo.setItemData(index, self.tr(original), role)

    def table(self, table, *, issues=False):
        with QSignalBlocker(table):
            for col in range(table.columnCount()):
                header = table.horizontalHeaderItem(col)
                if header is not None:
                    self._item(header, Qt.ItemDataRole.DisplayRole, 0)
                if issues:
                    for row in range(table.rowCount()):
                        cell = table.item(row, col)
                        if cell is not None:
                            self._item(cell, Qt.ItemDataRole.DisplayRole, 0)
                            self._item(cell, Qt.ItemDataRole.ToolTipRole, 1)
                            self._item(cell, Qt.ItemDataRole.AccessibleTextRole, 2)

    def _item(self, item, role, offset):
        original = item.data(_ORIGINAL + offset)
        if original is None:
            original = item.data(role)
            if not original or not self.en:
                return
            item.setData(_ORIGINAL + offset, original)
        item.setData(role, self.tr(original))

    def refresh(self, root):
        """Bind static copy once per language change or newly created panel."""
        for widget in (root, *root.findChildren(QWidget)):
            if widget.objectName() == "languageToggle":
                continue
            attrs = ["toolTip", "accessibleName"]
            if widget.isWindow():
                attrs.append("windowTitle")
            if isinstance(widget, (QAbstractButton, QLabel)):
                attrs.append("text")
            if isinstance(widget, (QLineEdit, QPlainTextEdit, QTextEdit)):
                attrs.append("placeholderText")
            for key in attrs:
                current = getattr(widget, key)()
                if not current:
                    continue
                original = self.source(widget, key, current)
                if self.tr(original) != current:
                    setter = getattr(widget, "set" + key[0].upper() + key[1:])
                    self._display(widget, key, setter, original)
            if isinstance(widget, QPlainTextEdit) and widget.property("_ui_prose"):
                current = widget.toPlainText()
                original = self.source(widget, "plain", current)
                if self.tr(original) != current:
                    self.plain(widget, original)
            if isinstance(widget, QPlainTextEdit) and widget.property("_ui_progress"):
                self._refresh_progress(widget)
            if isinstance(widget, QTabWidget):
                for index in range(widget.count()):
                    page = widget.widget(index)
                    title = page.property("_ui_tab") or widget.tabText(index)
                    page.setProperty("_ui_tab", title)
                    widget.setTabText(index, self.tr(title))
