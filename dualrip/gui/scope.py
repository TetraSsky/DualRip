"""Channel oscilloscope: one scope per voice or track of the playing sound, with mute and solo."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from . import audio
from .fitscroll import FitScrollArea

REFRESH_MS = 33
# samples read per refresh: the shown half plus room to find a trigger
WINDOW = 2048
CELL_MIN_WIDTH = 150
SCOPE_HEIGHT = 34
SCOPE_BACKGROUND = QColor(10, 14, 20)
SCOPE_GRID = QColor(40, 48, 60)
# each scope is scaled to its own recent peak, as channel videos do, never louder than this floor would make it
GAIN_FLOOR = 1024
# share of its previous peak a scope keeps per refresh, so the scale settles instead of jumping
PEAK_DECAY = 0.97
# one hue per channel, cycled like the scopes of a channel video
HUES = (200, 165, 120, 50, 28, 340, 290, 250)
UNITS = (('voices', 'Voices'), ('tracks', 'Tracks'))


def channel_color(index):
    """Returns the line color of a channel."""
    return QColor.fromHsv(HUES[index % len(HUES)], 170, 255)


def triggered(samples, span):
    """Returns span samples starting at the first rising zero crossing of the first half, so a periodic wave stands still."""
    if len(samples) < span:
        return samples
    head = samples[: len(samples) - span]
    rising = np.nonzero((head[:-1] < 0) & (head[1:] >= 0))[0]
    start = int(rising[0]) + 1 if len(rising) else len(samples) - span
    return samples[start : start + span]


class ScopeView(QWidget):
    """Draws the wave of one channel on a dark background."""

    def __init__(self, index, parent=None):
        """Starts an empty scope drawn in the channel's color."""
        super().__init__(parent)
        self._samples = None
        self._color = channel_color(index)
        self._dimmed = False
        self._peak = GAIN_FLOOR
        self.setMinimumHeight(SCOPE_HEIGHT)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_samples(self, samples, dimmed):
        """Shows the samples scaled to the channel's recent peak, dimmed for a channel out of the mix."""
        self._samples = samples
        self._dimmed = dimmed
        peak = int(np.abs(samples).max()) if samples is not None and len(samples) else 0
        self._peak = max(GAIN_FLOOR, peak, int(self._peak * PEAK_DECAY))
        self.update()

    def paintEvent(self, event):
        """Paints the center line and the wave."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect())
        painter.fillRect(rect, SCOPE_BACKGROUND)
        mid = rect.center().y()
        painter.setPen(QPen(SCOPE_GRID, 1))
        painter.drawLine(QPointF(rect.left(), mid), QPointF(rect.right(), mid))
        samples = self._samples
        if samples is None or not len(samples) or not samples.any():
            painter.end()
            return
        color = QColor(self._color)
        if self._dimmed:
            color.setAlpha(70)
        painter.setPen(QPen(color, 1.4))
        n = len(samples)
        xs = np.linspace(rect.left(), rect.right(), n)
        ys = mid - samples.astype(np.float32) / self._peak * (rect.height() / 2 - 2)
        path = QPainterPath(QPointF(xs[0], ys[0]))
        for x, y in zip(xs[1:], ys[1:]):
            path.lineTo(x, y)
        painter.drawPath(path)
        painter.end()


class LevelMeter(QWidget):
    """Vertical level bar of one channel."""

    def __init__(self, parent=None):
        """Starts at silence."""
        super().__init__(parent)
        self._level = 0.0
        self.setFixedWidth(6)

    def set_level(self, level):
        """Shows a level from 0 to 1."""
        self._level = max(0.0, min(1.0, level))
        self.update()

    def paintEvent(self, event):
        """Paints the bar from the bottom, green then yellow then red."""
        painter = QPainter(self)
        rect = self.rect()
        painter.fillRect(rect, SCOPE_BACKGROUND)
        height = int(rect.height() * self._level)
        if height:
            color = QColor(80, 200, 120) if self._level < 0.6 else (QColor(230, 200, 60) if self._level < 0.85 else QColor(230, 80, 60))
            painter.fillRect(rect.left(), rect.bottom() - height + 1, rect.width(), height, color)
        painter.end()


class ChannelCell(QFrame):
    """One channel: its name and what plays on it, its scope and level, and its mute and solo buttons."""

    toggled = Signal()

    def __init__(self, index, parent=None):
        """Builds the cell of channel index."""
        super().__init__(parent)
        self.index = index
        self.setFrameShape(QFrame.StyledPanel)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 4)
        lay.setSpacing(2)
        head = QHBoxLayout()
        self.title = QLabel(self)
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        font = self.title.font()
        font.setPointSizeF(font.pointSizeF() * 0.9)
        self.title.setFont(font)
        self.mute = self._button('M', 'Mute: leave this channel out of the mix')
        self.solo = self._button('S', 'Solo: hear only the soloed channels')
        head.addWidget(self.title)
        head.addWidget(self.mute)
        head.addWidget(self.solo)
        lay.addLayout(head)
        body = QHBoxLayout()
        body.setSpacing(3)
        self.scope = ScopeView(index, self)
        self.meter = LevelMeter(self)
        body.addWidget(self.scope)
        body.addWidget(self.meter)
        lay.addLayout(body)

    def _button(self, text, tip):
        """Returns a small checkable button that reports its changes."""
        button = QToolButton(self)
        button.setText(text)
        button.setToolTip(tip)
        button.setCheckable(True)
        button.setAutoRaise(True)
        button.setFocusPolicy(Qt.NoFocus)
        button.toggled.connect(lambda _checked: self.toggled.emit())
        return button

    def set_title(self, text):
        """Shows the channel's name and what plays on it."""
        if self.title.text() != text:
            self.title.setText(text)


class ChannelPanel(QFrame):
    """Oscilloscope of the playing sound's channels, folded under the player until opened."""

    view_changed = Signal(object, object) # unit or None when folded, muted flags by channel
    export_requested = Signal(str) # unit

    def __init__(self, parent=None):
        """Builds the header, folded, and an empty grid."""
        super().__init__(parent)
        self.setFrameShape(QFrame.StyledPanel)
        self._cells = []
        self._voices = 16
        self._units = [key for key, _ in UNITS]
        self._unit = 'voices'
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 6)
        head = QHBoxLayout()
        self.fold = QToolButton(self)
        self.fold.setText('Channels')
        self.fold.setCheckable(True)
        self.fold.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.fold.setArrowType(Qt.RightArrow)
        self.fold.setAutoRaise(True)
        self.fold.toggled.connect(self._folded)
        head.addWidget(self.fold)
        head.addStretch(1)
        self.unit_buttons = {}
        group = QButtonGroup(self)
        for key, title in UNITS:
            button = QPushButton(title, self)
            button.setCheckable(True)
            button.setFocusPolicy(Qt.NoFocus)
            group.addButton(button)
            button.clicked.connect(lambda _checked, k=key: self._set_unit(k))
            head.addWidget(button)
            self.unit_buttons[key] = button
        self.unit_buttons['voices'].setChecked(True)
        self.btn_unmute = QPushButton('Unmute all', self)
        self.btn_unmute.clicked.connect(self.unmute_all)
        self.btn_export = QPushButton('Export channels...', self)
        self.btn_export.clicked.connect(lambda: self.export_requested.emit(self._unit))
        for button in (self.btn_unmute, self.btn_export):
            button.setFocusPolicy(Qt.NoFocus)
            head.addWidget(button)
        lay.addLayout(head)
        # the grid scrolls when the window is too short for it, the details above staying readable
        self.scroll = FitScrollArea(self, self._row_height)
        self.body = QWidget(self.scroll)
        self.grid = QGridLayout(self.body)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(4)
        self.scroll.setWidget(self.body)
        lay.addWidget(self.scroll)
        self.timer = QTimer(self)
        self.timer.setInterval(REFRESH_MS)
        self.timer.timeout.connect(self._refresh)
        self._folded(False)

    def is_open(self):
        """Returns whether the scopes are shown."""
        return self.fold.isChecked()

    def set_open(self, opened):
        """Shows or folds the scopes."""
        self.fold.setChecked(opened)

    def configure(self, voices, units):
        """Sets the voice count of the sound's hardware and the units it offers, clearing the mutes."""
        self._voices = voices
        self._units = list(units)
        for key, button in self.unit_buttons.items():
            button.setVisible(key in self._units and len(self._units) > 1)
        if self._unit not in self._units:
            self._unit = self._units[0]
            self.unit_buttons.get(self._unit, self.unit_buttons['voices']).setChecked(True)
        self._rebuild(voices if self._unit == 'voices' else 0)

    def view(self):
        """Returns the unit and the muted flags of the mix, a None unit while folded."""
        if not self.is_open():
            return None, []
        solos = [cell.solo.isChecked() for cell in self._cells]
        if any(solos):
            return self._unit, [not s for s in solos]
        return self._unit, [cell.mute.isChecked() for cell in self._cells]

    def unmute_all(self):
        """Clears every mute and solo."""
        for cell in self._cells:
            for button in (cell.mute, cell.solo):
                button.blockSignals(True)
                button.setChecked(False)
                button.blockSignals(False)
        self._changed()

    def _folded(self, opened):
        """Shows or hides the grid and the controls, reporting the view."""
        self.fold.setArrowType(Qt.DownArrow if opened else Qt.RightArrow)
        self.scroll.setVisible(opened)
        for button in (*self.unit_buttons.values(), self.btn_unmute, self.btn_export):
            button.setEnabled(opened)
        if opened:
            self.timer.start()
        else:
            self.timer.stop()
        self.view_changed.emit(*self.view())

    def _set_unit(self, unit):
        """Switches between voices and tracks, clearing the mutes."""
        if unit == self._unit:
            return
        self._unit = unit
        self.unit_buttons[unit].setChecked(True)
        self._rebuild(self._voices if unit == 'voices' else 0)
        self._changed()

    def _rebuild(self, count):
        """Replaces the cells by count empty ones."""
        for cell in self._cells:
            cell.setParent(None)
            cell.deleteLater()
        self._cells = []
        self._grow(count)

    def _grow(self, count):
        """Adds cells up to count."""
        while len(self._cells) < count:
            cell = ChannelCell(len(self._cells), self.body)
            cell.toggled.connect(self._changed)
            self._cells.append(cell)
        self._place()

    def _place(self):
        """Lays the cells out in as many columns as fit the panel's width."""
        columns = max(2, self.width() // CELL_MIN_WIDTH)
        for k, cell in enumerate(self._cells):
            self.grid.addWidget(cell, k // columns, k % columns)
        self.scroll.fit()

    def _row_height(self, _width):
        """Returns the height of one row of cells, kept on screen when the window is short."""
        return max((cell.sizeHint().height() for cell in self._cells), default=0)

    def resizeEvent(self, event):
        """Lays the cells out again for the new width."""
        super().resizeEvent(event)
        self._place()

    def _changed(self):
        """Reports a new mix after a mute or a solo changed."""
        self.view_changed.emit(*self.view())

    def _name(self, index, owner):
        """Returns the title of a channel: its number, then the track and program playing on it."""
        prefix = f'CH {index + 1:02d}' if self._unit == 'voices' else f'Track {index:02d}'
        track, program = owner if owner is not None else (-1, -1)
        parts = []
        if self._unit == 'voices' and track >= 0:
            parts.append(f'T{track:02d}')
        if program >= 0:
            parts.append(f'prg {program}')
        return prefix + (f'  {" · ".join(parts)}' if parts else '')

    def _refresh(self):
        """Draws each channel's samples up to the playhead."""
        found = audio.scope(WINDOW)
        if found is None:
            for cell in self._cells:
                cell.scope.set_samples(None, False)
                cell.meter.set_level(0.0)
            return
        window, owners = found
        if len(window) > len(self._cells):
            self._grow(len(window))
        _unit, muted = self.view()
        for k, cell in enumerate(self._cells):
            samples = window[k] if k < len(window) else None
            owner = owners[k] if k < len(owners) else None
            cell.set_title(self._name(k, owner))
            if samples is None:
                cell.scope.set_samples(None, False)
                cell.meter.set_level(0.0)
                continue
            # half the window is shown, a whole buffer keeping fewer samples than the live one
            span = len(samples) // 2
            cell.scope.set_samples(triggered(samples, span), k < len(muted) and muted[k])
            cell.meter.set_level(float(np.abs(samples[-span:]).max()) / 32768.0)
