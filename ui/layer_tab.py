"""Hardstyle Layer tab: import a track, detect its beat, and layer hardstyle kicks onto it."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
                               QComboBox, QSlider, QSpinBox, QCheckBox, QFileDialog, QMessageBox)

from audio_engine import DEFAULT_SR, write_audio
from beat_layer import load_track, detect_tempo_and_phase, layer_hardstyle, style_steps, retime_track
from kick_generator import STYLE_PRESETS
from effects import distortion, eq3, saturation
from ai_separate import separate_stems, without_drums
from kick_generator import style_effects


class LayerTab(QWidget):
    def __init__(self, window):
        super().__init__()
        self.win = window
        self.path: str | None = None
        self.track = None
        self.bpm: float | None = None
        self.first_beat: float = 0.0
        self.result = None
        self.stems: dict | None = None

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
        self.style.currentTextChanged.connect(self._on_style_changed)
        self.bpm_spin = QSpinBox()
        self.bpm_spin.setRange(100, 350)
        self.bpm_spin.setValue(150)
        self.kick_gain = QSlider(Qt.Horizontal)
        self.kick_gain.setRange(0, 150)
        self.kick_gain.setValue(90)
        self.track_gain = QSlider(Qt.Horizontal)
        self.track_gain.setRange(0, 150)
        self.track_gain.setValue(80)
        self.track_drive = QSlider(Qt.Horizontal)
        self.track_drive.setRange(0, 100)
        self.track_drive.setValue(35)
        self.ai_drums = QCheckBox("AI: replace the drums (vocals, bass and melody stay)")
        self.ai_drums.setToolTip("Run 'AI SEPARATE' first. Demucs splits the song into stems.")
        self.restyle = QCheckBox("Give the whole track the style's sound (EQ, saturation, drive)")
        self.restyle.setChecked(True)
        self.duck = QSlider(Qt.Horizontal)
        self.duck.setRange(0, 80)
        self.duck.setValue(30)
        self.retime = QCheckBox("Stretch the track to the BPM above (keeps pitch)")
        self.retime.setChecked(True)
        self.roll = QCheckBox("Kick roll at the end of every 4th bar")
        self.roll.setChecked(True)
        rows = [
            ("Rhythm style", self.style),
            ("BPM (detected, can be changed)", self.bpm_spin),
            ("Kick level", self.kick_gain),
            ("Track level", self.track_gain),
            ("Sidechain duck (track dips under kicks)", self.duck),
            ("Drive on the track (hardstyle grit)", self.track_drive),
        ]
        for r, (label, ctrl) in enumerate(rows):
            grid.addWidget(QLabel(label), r, 0)
            grid.addWidget(ctrl, r, 1)
        grid.addWidget(self.retime, len(rows), 1)
        grid.addWidget(self.restyle, len(rows) + 2, 1)
        grid.addWidget(self.ai_drums, len(rows) + 3, 1)
        grid.addWidget(self.roll, len(rows) + 1, 1)
        lay.addLayout(grid)

        btns = QHBoxLayout()
        for text, slot, name in [
            ("AI SEPARATE (once, slow)", self.run_separation, ""),
            ("▶ BUILD & PREVIEW", self.build_and_play, "accent"),
            ("■ STOP", self.win.engine.stop, ""),
            ("MAKE & EXPORT", self.export_mix, ""),
        ]:
            b = QPushButton(text)
            if name:
                b.setObjectName(name)
            b.clicked.connect(slot)
            btns.addWidget(b)
        lay.addLayout(btns)
        lay.addWidget(QLabel("The kick sound comes from the Kick Designer and Effects tabs. The rhythm comes "
                             "from the style chosen here. Stretching keeps the pitch but can soften very busy "
                             "transients. Beat detection works best on tracks with a clear, steady beat."))
        lay.addStretch()

    def run_separation(self) -> None:
        if self.path is None:
            self.win.statusBar().showMessage("Import a track first")
            return
        self.win.statusBar().showMessage("AI separating the song... this can take a few minutes")
        try:
            self.stems = separate_stems(self.path, DEFAULT_SR)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "AI separation failed",
                                f"{e}\n\nNeeds the demucs package and an internet connection the first time "
                                "(to download the model).")
            return
        self.win.statusBar().showMessage("AI separation done: drums, bass, vocals, other")
        self.ai_drums.setChecked(True)

    def _on_style_changed(self, name: str) -> None:
        self.bpm_spin.setValue(int(STYLE_PRESETS[name]["bpm"]))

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
        target = float(self.bpm_spin.value())
        first = self.first_beat
        if self.ai_drums.isChecked() and self.stems is not None:
            track = without_drums(self.stems)
        if self.retime.isChecked() and self.bpm and abs(target - self.bpm) > 0.5:
            track, first = retime_track(track, self.bpm, target, first)
        if self.restyle.isChecked():
            fx = style_effects(self.style.currentText())
            track = eq3(track, sr, fx.eq_low * 0.5, fx.eq_mid * 0.5, fx.eq_high * 0.5, fx.eq_mid_freq)
            track = saturation(track, fx.saturation * 0.6)
        drive = self.track_drive.value() / 100.0
        if drive > 0:
            track = distortion(track, drive=drive * 0.6, clip=0.95).astype(np.float32)
        return layer_hardstyle(
            track, sr, target, first,
            self.win.kick, self.win.fx, style_steps(self.style.currentText()),
            kick_gain=self.kick_gain.value() / 100.0,
            track_gain=self.track_gain.value() / 100.0,
            roll_bar_end=self.roll.isChecked(),
            duck=self.duck.value() / 100.0,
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
        out, _ = QFileDialog.getSaveFileName(self, "Export mix", f"{Path(self.path).stem} hardstyle.mp3",
                                             "Audio (*.wav *.mp3 *.flac *.ogg);;WAV (*.wav);;MP3 (*.mp3);;FLAC (*.flac);;OGG Vorbis (*.ogg)")
        if not out:
            return
        try:
            track = load_track(self.path, sr)
            write_audio(out, self._build(sr, track), sr, depth)
            self.win.statusBar().showMessage(f"Exported {Path(out).name}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Export failed", str(e))
