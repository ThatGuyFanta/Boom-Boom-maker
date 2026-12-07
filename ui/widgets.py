"""Custom widgets: knobs, waveform display and draggable envelope editors."""
from __future__ import annotations

from math import log, exp

import numpy as np
from PySide6.QtCore import Qt, Signal, QPointF, QRectF
from PySide6.QtGui import QPainter, QPen, QColor, QPainterPath, QBrush, QLinearGradient
from PySide6.QtWidgets import (QWidget, QDial, QLabel, QVBoxLayout, QGridLayout)

PURPLE = QColor("#b44cff")
BLUE = QColor("#3ec5ff")
GRID = QColor("#25252e")
PANEL = QColor("#0f0f15")


class Knob(QWidget):
    """Rotary knob that maps a 0..1000 dial range onto [minimum, maximum]."""
    changed = Signal(float)
    STEPS = 1000

    def __init__(self, label: str, minimum: float, maximum: float, value: float,
                 integer: bool = False, parent=None):
        super().__init__(parent)
        self._min, self._max = float(minimum), float(maximum)
        self._int = integer
        self.dial = QDial()
        self.dial.setRange(0, self.STEPS)
        self.dial.setNotchesVisible(True)
        self.dial.setFixedSize(58, 58)
        self.title = QLabel(label)
        self.title.setAlignment(Qt.AlignCenter)
        self.title.setObjectName("knobTitle")
        self.value_label = QLabel()
        self.value_label.setAlignment(Qt.AlignCenter)
        self.value_label.setObjectName("knobValue")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(1)
        lay.addWidget(self.dial, alignment=Qt.AlignHCenter)
        lay.addWidget(self.title)
        lay.addWidget(self.value_label)
        self.set_value(value, emit=False)
        self.dial.valueChanged.connect(self._on_dial)

    def _from_pos(self, pos: int) -> float:
        return self._min + (self._max - self._min) * pos / self.STEPS

    def _to_pos(self, v: float) -> int:
        if self._max <= self._min:
            return 0
        return int(round((v - self._min) / (self._max - self._min) * self.STEPS))

    def value(self) -> float:
        v = self._from_pos(self.dial.value())
        return float(int(round(v))) if self._int else v

    def set_value(self, v: float, emit: bool = True) -> None:
        self.dial.blockSignals(True)
        self.dial.setValue(self._to_pos(float(v)))
        self.dial.blockSignals(False)
        self._update_label()
        if emit:
            self.changed.emit(self.value())

    def _update_label(self) -> None:
        v = self.value()
        self.value_label.setText(f"{v:.0f}" if self._int else f"{v:.3g}")

    def _on_dial(self, _pos: int) -> None:
        self._update_label()
        self.changed.emit(self.value())


class KnobPanel(QWidget):
    """A grid of knobs. specs: (key, label, min, max, default, integer)."""
    changed = Signal(str, float)

    def __init__(self, specs, columns: int = 4, parent=None):
        super().__init__(parent)
        self.knobs: dict[str, Knob] = {}
        grid = QGridLayout(self)
        grid.setSpacing(6)
        for i, (key, label, lo, hi, default, integer) in enumerate(specs):
            knob = Knob(label, lo, hi, default, integer)
            knob.changed.connect(lambda v, k=key: self.changed.emit(k, v))
            self.knobs[key] = knob
            grid.addWidget(knob, i // columns, i % columns)

    def values(self) -> dict[str, float]:
        return {k: knob.value() for k, knob in self.knobs.items()}

    def set_values(self, values: dict) -> None:
        for k, v in values.items():
            if k in self.knobs:
                self.knobs[k].set_value(v, emit=False)


class WaveformView(QWidget):
    """Min/max waveform display with an optional animated playhead."""

    COLUMNS = 900

    def __init__(self, parent=None):
        super().__init__(parent)
        self._mins = np.zeros(1, dtype=np.float32)
        self._maxs = np.zeros(1, dtype=np.float32)
        self._playhead = -1.0
        self.setMinimumHeight(170)
        self.setObjectName("waveform")

    def set_audio(self, audio) -> None:
        mono = np.asarray(audio, dtype=np.float32)
        if mono.ndim == 2:
            mono = mono.mean(axis=1)
        if mono.size == 0:
            mono = np.zeros(1, dtype=np.float32)
        buckets = np.array_split(mono, min(self.COLUMNS, mono.size))
        self._mins = np.array([b.min() for b in buckets], dtype=np.float32)
        self._maxs = np.array([b.max() for b in buckets], dtype=np.float32)
        self.update()

    def set_playhead(self, fraction: float) -> None:
        self._playhead = fraction
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.fillRect(self.rect(), PANEL)
        mid = r.center().y()
        p.setPen(QPen(GRID, 1))
        p.drawLine(QPointF(r.left(), mid), QPointF(r.right(), mid))
        for frac in (0.25, 0.5, 0.75):
            x = r.left() + r.width() * frac
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))

        n = len(self._mins)
        half = r.height() / 2 * 0.9
        grad = QLinearGradient(0, r.top(), 0, r.bottom())
        grad.setColorAt(0.0, PURPLE)
        grad.setColorAt(1.0, BLUE)
        p.setPen(QPen(QBrush(grad), 1.2))
        for i in range(n):
            x = r.left() + (i / max(n - 1, 1)) * r.width()
            y_top = mid - self._maxs[i] * half
            y_bot = mid - self._mins[i] * half
            p.drawLine(QPointF(x, y_top), QPointF(x, y_bot))

        if 0.0 <= self._playhead <= 1.0:
            x = r.left() + self._playhead * r.width()
            p.setPen(QPen(QColor("#ffffff"), 1.5))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
        p.end()


class EnvelopeEditor(QWidget):
    """Breakpoint envelope: drag points, double-click to add, right-click to remove.
    x is normalised time 0..1; y spans [ymin, ymax] (linear or logarithmic)."""

    changed = Signal()
    PAD = 12

    def __init__(self, title: str, ymin: float, ymax: float, log_scale: bool = False,
                 color: QColor = PURPLE, parent=None):
        super().__init__(parent)
        self.title = title
        self._ymin, self._ymax = ymin, ymax
        self._log = log_scale
        self._color = color
        self.points: list[list[float]] = [[0.0, ymin], [1.0, ymin]]
        self._drag: int | None = None
        self.setMinimumHeight(130)
        self.setToolTip(f"{title}: drag points, double-click to add, right-click to remove")

    def set_points(self, pts) -> None:
        self.points = sorted([[float(x), float(y)] for x, y in pts])
        self.update()

    # coordinate helpers -------------------------------------------------
    def _area(self) -> QRectF:
        return QRectF(self.rect()).adjusted(self.PAD, self.PAD, -self.PAD, -self.PAD)

    def _norm_y(self, y: float) -> float:
        if self._log:
            lo, hi = log(self._ymin), log(self._ymax)
            return min(max((log(max(y, self._ymin)) - lo) / (hi - lo), 0.0), 1.0)
        return min(max((y - self._ymin) / (self._ymax - self._ymin), 0.0), 1.0)

    def _denorm_y(self, t: float) -> float:
        if self._log:
            lo, hi = log(self._ymin), log(self._ymax)
            return exp(lo + t * (hi - lo))
        return self._ymin + t * (self._ymax - self._ymin)

    def _to_px(self, x: float, y: float) -> QPointF:
        a = self._area()
        return QPointF(a.left() + x * a.width(), a.bottom() - self._norm_y(y) * a.height())

    def _from_px(self, pos: QPointF) -> tuple[float, float]:
        a = self._area()
        x = min(max((pos.x() - a.left()) / a.width(), 0.0), 1.0)
        t = min(max((a.bottom() - pos.y()) / a.height(), 0.0), 1.0)
        return x, self._denorm_y(t)

    def _nearest(self, pos: QPointF) -> int | None:
        best, best_d = None, 14.0
        for i, (x, y) in enumerate(self.points):
            q = self._to_px(x, y)
            d = ((q.x() - pos.x()) ** 2 + (q.y() - pos.y()) ** 2) ** 0.5
            if d < best_d:
                best, best_d = i, d
        return best

    # events -------------------------------------------------------------
    def mousePressEvent(self, e):
        pos = e.position()
        idx = self._nearest(pos)
        if e.button() == Qt.RightButton:
            if idx is not None and 0 < idx < len(self.points) - 1:
                del self.points[idx]
                self.changed.emit()
                self.update()
            return
        if idx is not None:
            self._drag = idx
        else:
            x, y = self._from_px(pos)
            self.points.append([x, y])
            self.points.sort()
            self._drag = next(i for i, p in enumerate(self.points) if p[0] == x and p[1] == y)
            self.changed.emit()
            self.update()

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        i = self._drag
        x, y = self._from_px(e.position())
        if i == 0:
            x = 0.0
        elif i == len(self.points) - 1:
            x = 1.0
        else:
            x = min(max(x, self.points[i - 1][0] + 1e-3), self.points[i + 1][0] - 1e-3)
        self.points[i] = [x, y]
        self.changed.emit()
        self.update()

    def mouseReleaseEvent(self, _e):
        self._drag = None

    # painting -----------------------------------------------------------
    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), PANEL)
        a = self._area()
        p.setPen(QPen(GRID, 1))
        for frac in (0.25, 0.5, 0.75):
            p.drawLine(QPointF(a.left(), a.top() + a.height() * frac),
                       QPointF(a.right(), a.top() + a.height() * frac))
            p.drawLine(QPointF(a.left() + a.width() * frac, a.top()),
                       QPointF(a.left() + a.width() * frac, a.bottom()))
        if len(self.points) >= 2:
            path = QPainterPath()
            first = self._to_px(*self.points[0])
            path.moveTo(first)
            for x, y in self.points[1:]:
                path.lineTo(self._to_px(x, y))
            fill = QPainterPath(path)
            fill.lineTo(a.right(), a.bottom())
            fill.lineTo(a.left(), a.bottom())
            fill.closeSubpath()
            fc = QColor(self._color)
            fc.setAlpha(45)
            p.fillPath(fill, fc)
            p.setPen(QPen(self._color, 2))
            p.drawPath(path)
        p.setBrush(QBrush(BLUE))
        p.setPen(QPen(QColor("#ffffff"), 1))
        for x, y in self.points:
            p.drawEllipse(self._to_px(x, y), 4, 4)
        p.setPen(QPen(QColor("#9a9aaa")))
        p.drawText(self.rect().adjusted(8, 4, 0, 0), Qt.AlignLeft | Qt.AlignTop, self.title)
        p.end()
