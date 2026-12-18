"""Speaker list on the right of the Transcription tab (spec #40, #45): one
row per speaker, ranked by share, with in-place renaming and a check mark
for a Tentative match (#47), a play button (#48) and a cross that removes a
name. The name field suggests Known speakers as you type. Shows what a
SpeakerView says; applying a name and playing are left to the page
(renameRequested, confirmRequested, resetRequested, playRequested)."""

from PySide6.QtCore import QSize, QStringListModel, Qt, Signal
from PySide6.QtWidgets import QSizePolicy
from PySide6.QtWidgets import (
    QCompleter,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from qt_app import icons

ICON_SIZE = QSize(14, 14)


def _tool_button(icon, tooltip):
    button = QToolButton()
    button.setIcon(icon)
    button.setIconSize(ICON_SIZE)
    button.setToolTip(tooltip)
    button.setAutoRaise(True)
    button.setCursor(Qt.PointingHandCursor)
    return button


class _NameEdit(QLineEdit):
    """Return and focus loss apply, Esc cancels - each at most once, since
    applying rebuilds the list and deletes this field."""
    applied = Signal(str)
    cancelled = Signal()

    def __init__(self, text, known_names=()):
        super().__init__(text)
        self._done = False
        self.returnPressed.connect(self.apply)
        if known_names:
            # Known speakers as you type, matched anywhere in the name
            # ("linn" finds "Clemens Linnhoff"), so names are spelled the
            # same way every time. A new name can still be typed freely.
            # The model needs a parent, or Python frees it at once (empty list).
            completer = QCompleter(QStringListModel(sorted(known_names, key=str.casefold), self), self)
            completer.setCaseSensitivity(Qt.CaseInsensitive)
            completer.setFilterMode(Qt.MatchContains)
            self.setCompleter(completer)
            # Picking a suggestion applies it, like Return on a typed name.
            completer.activated.connect(self._apply_text)

    def _apply_text(self, text):
        self.setText(text)
        self.apply()

    def _popup_open(self):
        completer = self.completer()
        return completer is not None and completer.popup().isVisible()

    def apply(self):
        if not self._done:
            self._done = True
            self.applied.emit(self.text())

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            if not self._done:
                self._done = True
                self.cancelled.emit()
            return
        super().keyPressEvent(event)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        # The suggestion list takes the focus while it is open; the name is
        # applied when it is picked or typed, not then.
        if not self._popup_open():
            self.apply()


class _SpeakerRow(QWidget):
    def __init__(self, speaker, hint, tentative, named, known_names,
                 on_rename, on_confirm, on_reset, on_play):
        super().__init__()
        self._speaker = speaker
        self._known_names = known_names
        self._on_rename = on_rename
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 4)
        outer.setSpacing(0)

        self._row = QHBoxLayout()
        self._row.setSpacing(6)
        outer.addLayout(self._row)

        dot = QLabel("●")
        dot.setStyleSheet(f"color: {speaker.color};")
        self._row.addWidget(dot)

        self._name = QLabel(speaker.label)
        self._name.setStyleSheet(f"color: {speaker.color};")
        self._name.setToolTip(speaker.label)
        # A long name shrinks with the column instead of widening the list.
        self._name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self._name.setMinimumWidth(40)
        if tentative:
            font = self._name.font()
            font.setItalic(True)
            self._name.setFont(font)
            self._name.setToolTip(f"Probably {tentative}")
        self._row.addWidget(self._name, 1)

        share = QLabel(f"{speaker.share * 100:.0f}%")
        share.setProperty("role", "muted")
        self._row.addWidget(share)

        play = _tool_button(icons.play(speaker.color), "Play this speaker's longest turn")
        play.clicked.connect(lambda: on_play(speaker.label))
        self._row.addWidget(play)

        self._check = None
        if tentative:
            self._check = _tool_button(icons.check(), f"Yes, this is {tentative}")
            self._check.clicked.connect(lambda: on_confirm(speaker.label))
            self._row.addWidget(self._check)

        self._pencil = _tool_button(icons.pencil(), "Rename")
        self._pencil.clicked.connect(self._start_edit)
        self._row.addWidget(self._pencil)

        # Unnamed speakers keep the cross's room, so the shares line up.
        self._cross = _tool_button(icons.cross(), "Remove this name (back to an unnamed speaker)")
        self._cross.clicked.connect(lambda: on_reset(speaker.label))
        policy = self._cross.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self._cross.setSizePolicy(policy)
        self._cross.setVisible(named)
        self._named = named
        self._row.addWidget(self._cross)

        if hint:
            hint_label = QLabel(hint)
            hint_label.setProperty("role", "hint")
            hint_label.setWordWrap(True)
            outer.addWidget(hint_label)

    def _start_edit(self):
        self._name.hide()
        self._pencil.hide()
        for button in (self._check, self._cross):
            if button:
                button.hide()
        edit = _NameEdit(self._speaker.label, self._known_names)
        edit.applied.connect(lambda name: self._on_rename(self._speaker.label, name))
        edit.cancelled.connect(lambda: self._end_edit(edit, save))
        # No focus for the save icon: clicking it must not count as focus
        # loss first, or the name would be applied twice.
        save = _tool_button(icons.check(), "Save name")
        save.setFocusPolicy(Qt.NoFocus)
        save.clicked.connect(edit.apply)
        self._row.insertWidget(1, edit, 1)
        self._row.insertWidget(2, save)
        edit.setFocus()
        edit.selectAll()

    def _end_edit(self, edit, save):
        edit.deleteLater()
        save.deleteLater()
        self._name.show()
        self._pencil.show()
        if self._check:
            self._check.show()
        self._cross.setVisible(self._named)


class SpeakerList(QWidget):
    renameRequested = Signal(str, str)  # current Speaker label, typed name
    confirmRequested = Signal(str)      # Speaker label of a Tentative match
    resetRequested = Signal(str)        # Speaker label whose name to remove
    playRequested = Signal(str)         # Speaker label: play its longest turn

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)

        title = QLabel("Speakers")
        title.setStyleSheet("font-weight: 600;")
        outer.addWidget(title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        # Rows always fit the column's width; only the height scrolls.
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(scroll, 1)
        rows_widget = QWidget()
        self._rows = QVBoxLayout(rows_widget)
        self._rows.setContentsMargins(0, 0, 0, 0)
        self._rows.setSpacing(4)
        self._rows.addStretch(1)
        scroll.setWidget(rows_widget)

    def show_view(self, view, known_names=()):
        """Rebuilds every row from `view` (a SpeakerView), ranked by share;
        `known_names` (Known speakers) are suggested while typing a name."""
        while self._rows.count() > 1:
            item = self._rows.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for speaker in view.speakers():
            row = _SpeakerRow(speaker, view.enroll_hint(speaker.label),
                              view.tentative_name(speaker.label),
                              view.is_named(speaker.label), list(known_names),
                              self.renameRequested.emit, self.confirmRequested.emit,
                              self.resetRequested.emit, self.playRequested.emit)
            self._rows.insertWidget(self._rows.count() - 1, row)
