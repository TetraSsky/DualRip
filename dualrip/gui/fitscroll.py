"""Scroll area that sizes itself to its content height."""

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QFrame, QScrollArea, QSizePolicy, QWidget


def fit_height(widget, width):
    """Returns the height of a widget laid out at a width."""
    h = widget.heightForWidth(width) if widget.hasHeightForWidth() and width > 0 else -1
    return h if h > 0 else widget.sizeHint().height()


class FitScrollArea(QScrollArea):
    """Vertical scroll area that sizes itself to its content height, shrinking no lower than a floor that stays readable."""

    def __init__(self, parent=None, floor=None):
        """Creates the area, floor giving at a viewport width the content height kept on screen, nothing kept when omitted."""
        super().__init__(parent)
        self._floor = floor
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        self.viewport().setBackgroundRole(QPalette.Window)
        self.viewport().installEventFilter(self)

    def content_height(self):
        """Returns the content height at the current viewport width."""
        return fit_height(self.widget(), self.viewport().width())

    def fit(self):
        """Updates the scroll range and preferred height after content changes."""
        w = self.widget()
        if w is not None:
            # child layouts are invalidated first, which forces wrapped heights to be recomputed
            for child in w.findChildren(QWidget):
                if child.layout() is not None:
                    child.layout().invalidate()
                    child.updateGeometry()
            w.layout().invalidate()
            w.setMinimumHeight(0)
            w.setMinimumHeight(self.content_height())
            self.updateGeometry()

    def sizeHint(self):
        """Returns the size hint with the height of the content."""
        hint = super().sizeHint()
        if self.widget() is not None:
            hint.setHeight(self.content_height() + 2 * self.frameWidth())
        return hint

    def minimumSizeHint(self):
        """Returns the minimum size hint with the height of the floor."""
        hint = super().minimumSizeHint()
        if self.widget() is not None and self._floor is not None:
            floor = min(self.content_height(), self._floor(self.viewport().width()))
            hint.setHeight(floor + 2 * self.frameWidth())
        return hint

    def eventFilter(self, obj, event):
        # a visible scroll bar narrows the viewport, which changes wrapped label heights
        """Refits the content when the viewport width changes."""
        if obj is self.viewport() and event.type() == QEvent.Resize and event.oldSize().width() != event.size().width():
            self.fit()
        return super().eventFilter(obj, event)
