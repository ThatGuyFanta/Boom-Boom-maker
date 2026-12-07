"""Custom widgets: knobs, waveform display and draggable envelope editors."""
from __future__ import annotations

import math
from math import log, exp

import numpy as np
from PySide6.QtCore import Qt, Signal, QPointF, QRectF
from PySide6.QtGui import (QPainter, QPen, QColor, QPainterPath, QBrush, QLinearGradient,
                           QRadialGradient, QConicalGradient)
from PySide6.QtWidgets import QWidget, QGridLayout

PURPLE = QColor("#b44cff")
BLUE = QColor("#3ec5ff")
GRID = QColor("#25252e")
PANEL = QColor("#0f0f15")


def _fmt(v: float, integer: bool = False) -> str:
    if integer or abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.3g}"


class Knob(QWidget):
    """Painted neon rotary knob. Drag up/down (Shift for fine), or scroll to adjust."""
    changed = Signal(float)
    SWEEP = 270.0          # degrees of travel
    START = 225.0          # angle (deg, CCW from 3 o'clock) where the value is at minimum

    def __init__(self, label: str, minimum: float, maximum: float, value: float,
                 integer: bool = False, parent=None):
        super().__init__(parent)
        self._min, self._max = float(minimum), float(maximum)
        self._int = integer
        self._label = label
        self._t = 0.0
        self._hover = False
        self._drag_y: float | None = None
        self._drag_t0 = 0.0
        self.setFixedSize(84, 100)
        self.setCursor(Qt.SizeVerCursor)
        self.setToolTip(label)
        self.setMouseTracking(True)
        self.set_value(value, emit=False)

    # value <-> normalised position ---------------------------------------
    def value(self) -> float:
        v = self._min + (self._max - self._min) * self._t
        return float(int(round(v))) if self._int else v

    def set_value(self, v: float, emit: bool = True) -> None:
        span = self._max - self._min
        self._t = 0.0 if span <= 0 else min(max((float(v) - self._min) / span, 0.0), 1.0)
        self.update()
        if emit:
            self.changed.emit(self.value())

    def _set_t(self, t: float) -> None:
        new_t = min(max(t, 0.0), 1.0)
        if new_t != self._t:
            self._t = new_t
            self.update()
            self.changed.emit(self.value())

    # interaction ----------------------------------------------------------
    def enterEvent(self, _e):
        self._hover = True
        self.update()

    def leaveEvent(self, _e):
        self._hover = False
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._drag_y = e.position().y()
            self._drag_t0 = self._t

    def mouseMoveEvent(self, e):
        if self._drag_y is None:
            return
        dy = self._drag_y - e.position().y()
        sensitivity = 600.0 if e.modifiers() & Qt.ShiftModifier else 160.0
        self._set_t(self._drag_t0 + dy / sensitivity)

    def mouseReleaseEvent(self, _e):
        self._drag_y = None

    def wheelEvent(self, e):
        step = 0.01 if e.modifiers() & Qt.ShiftModifier else 0.03
        self._set_t(self._t + (step if e.angleDelta().y() > 0 else -step))

    # painting -------------------------------------------------------------
    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        size = 62.0
        cx, cy = self.width() / 2, 8 + size / 2
        ring = QRectF(cx - size / 2 + 5, cy - size / 2 + 5, size - 10, size - 10)

        # body
        body = QRadialGradient(cx, cy - 6, size / 2)
        body.setColorAt(0.0, QColor("#2a2a36"))
        body.setColorAt(1.0, QColor("#0b0b10"))
        p.setPen(QPen(QColor("#33334a"), 1))
        p.setBrush(QBrush(body))
        p.drawEllipse(QRectF(cx - size / 2, cy - size / 2, size, size))

        # track
        p.setPen(QPen(QColor("#1d1d28"), 4, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(ring, int(-self.START * 16), int(-self.SWEEP * 16))

        # value arc with glow
        span = -self.SWEEP * self._t
        grad = QConicalGradient(cx, cy, -self.START)
        grad.setColorAt(0.0, PURPLE)
        grad.setColorAt(1.0, BLUE)
        if self._t > 0.005:
            glow = QColor(PURPLE)
            glow.setAlpha(70 if not self._hover else 120)
            p.setPen(QPen(glow, 9, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(ring, int(-self.START * 16), int(span * 16))
            p.setPen(QPen(QBrush(grad), 3.5, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(ring, int(-self.START * 16), int(span * 16))

        # pointer
        angle = math.radians(self.START - self.SWEEP * self._t)
        r0, r1 = size / 2 - 17, size / 2 - 6
        p.setPen(QPen(QColor("#ffffff"), 2.2, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(cx + r0 * math.cos(angle), cy - r0 * math.sin(angle)),
                   QPointF(cx + r1 * math.cos(angle), cy - r1 * math.sin(angle)))

        # labels
        p.setPen(QPen(QColor("#b9b9cc")))
        f = p.font()
        f.setPointSize(8)
        f.setBold(True)
        p.setFont(f)
        p.drawText(QRectF(0, cy + size / 2 + 2, self.width(), 14), Qt.AlignCenter, self._label)
        p.setPen(QPen(QColor("#3ec5ff")))
        f.setBold(False)
        p.setFont(f)
        text = _fmt(self.value(), self._int)
        p.drawText(QRectF(0, cy + size / 2 + 15, self.width(), 14), Qt.AlignCenter, text)
        p.end()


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
