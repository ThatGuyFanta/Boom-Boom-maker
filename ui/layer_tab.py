"""Hardstyle Layer tab: import a track, detect its beat, and layer hardstyle kicks onto it."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
                               QComboBox, QSlider, QSpinBox, QCheckBox, QFileDialog, QMessageBox)

from audio_engine import DEFAULT_SR, write_wav, write_audio
from beat_layer import load_track, detect_tempo_and_phase, layer_hardstyle, style_steps
from kick_generator import STYLE_PRESETS


class LayerTab(QWidget):
    def __init__(self, window):
        super().__init__()
        self.win = window
        self.path: str | None = None
        self.track = None
        self.bpm: float | None = None
        self.first_beat: float = 0.0
        self.result = None

        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        import_btn = QPushButton("IMPORT TRACK (MP3 / WAV)")
        import_btn.clicked.connect(self.import_track)
        top.addWidget(import_btn)
        top.addStretch()
        lay.addLayout(top)
        self.info = QLabel("No track loaded. Its tempo and beat grid are detected automatically.")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)

        grid = QGridLayout()
        self.style = QComboBox()
        self.style.addItems(list(STYLE_PRESETS))
        self.bpm_spin = QSpinBox()
        self.bpm_spin.setRange(100, 300)
        self.bpm_spin.setValue(150)
        self.kick_gain = QSlider(Qt.Horizontal)
        self.kick_gain.setRange(0, 150)
        self.kick_gain.setValue(90)
        self.track_gain = QSlider(Qt.Horizontal)
        self.track_gain.setRange(0, 150)
        self.track_gain.setValue(80)
        self.roll = QCheckBox("Kick roll at the end of every 4th bar")
        self.roll.setChecked(True)
        rows = [
            ("Rhythm style", self.style),
            ("BPM (detected, can be changed)", self.bpm_spin),
            ("Kick level", self.kick_gain),
            ("Track level", self.track_gain),
        ]
        for r, (label, ctrl) in enumerate(rows):
            grid.addWidget(QLabel(label), r, 0)
            grid.addWidget(ctrl, r, 1)
        grid.addWidget(self.roll, len(rows), 1)
        lay.addLayout(grid)

        btns = QHBoxLayout()
        for text, slot, name in [
            ("▶ BUILD & PREVIEW", self.build_and_play, "accent"),
            ("■ STOP", self.win.engine.stop, ""),
            ("EXPORT MIXED (WAV/MP3)", self.export_mix, ""),
        ]:
            b = QPushButton(text)
            if name:
                b.setObjectName(name)
            b.clicked.connect(slot)
            btns.addWidget(b)
        lay.addLayout(btns)
        lay.addWidget(QLabel("The kick sound comes from the Kick Designer and Effects tabs. The rhythm comes "
                             "from the style chosen here. Beat detection works best on tracks with a clear, "
                             "steady beat; if the grid drifts, change the BPM by hand."))
        lay.addStretch()

    def import_track(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import track", "",
                                              "Audio (*.mp3 *.wav *.flac *.ogg)")
        if not path:
            return
        try:
            track = load_track(path, DEFAULT_SR)
            bpm, first = detect_tempo_and_phase(track, DEFAULT_SR)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Import failed",
                                f"Could not read or analyse that file:\n{e}\n\n"
                                "MP3 needs a recent soundfile/libsndfile build.")
            return
        self.path, self.track, self.bpm, self.first_beat = path, track, bpm, first
        self.bpm_spin.setValue(int(round(bpm)))
        self.info.setText(f"{Path(path).name}: detected {bpm:.1f} BPM, first beat at {first:.2f} s, "
                          f"{len(track) / DEFAULT_SR:.0f} s long.")
        self.win.statusBar().showMessage(f"Analysed {Path(path).name}")

    def _build(self, sr: int, track):
        return layer_hardstyle(
            track, sr, float(self.bpm_spin.value()), self.first_beat,
            self.win.kick, self.win.fx, style_steps(self.style.currentText()),
            kick_gain=self.kick_gain.value() / 100.0,
            track_gain=self.track_gain.value() / 100.0,
            roll_bar_end=self.roll.isChecked(),
        )

    def build_and_play(self) -> None:
        if self.track is None:
            self.win.statusBar().showMessage("Import a track first")
            return
        self.result = self._build(DEFAULT_SR, self.track)
        self.win.wave.set_audio(self.result)
        try:
            self.win.engine.play(self.result, DEFAULT_SR)
            self.win.statusBar().showMessage("Playing hardstyle layer")
        except RuntimeError as e:
            self.win.statusBar().showMessage(str(e))

    def export_mix(self) -> None:
        if self.path is None:
            self.win.statusBar().showMessage("Import a track first")
            return
        sr, depth = self.win._export_format()
        out, _ = QFileDialog.getSaveFileName(self, "Export mix", f"{Path(self.path).stem} hardstyle.wav",
                                             "Audio (*.wav *.mp3)")
        if not out:
            return
        try:
            track = load_track(self.path, sr)
            write_audio(out, self._build(sr, track), sr, depth)
            self.win.statusBar().showMessage(f"Exported {Path(out).name}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Export failed", str(e))
