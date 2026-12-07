"""AI Style Converter tab: import any track and turn it into Hardstyle / Gabber / Uptempo etc."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton,
    QComboBox, QSlider, QSpinBox, QCheckBox, QFileDialog, QMessageBox, QGroupBox,
)

from audio_engine import DEFAULT_SR, write_audio
from beat_layer import (
    load_track, detect_tempo_and_phase, layer_style, style_steps,
    TARGET_STYLES, suggest_style,
)
from kick_generator import STYLE_PRESETS, style_kick, style_effects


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

        # --- Import ---
        top = QHBoxLayout()
        import_btn = QPushButton("IMPORT TRACK (MP3 / WAV / FLAC)")
        import_btn.setObjectName("accent")
        import_btn.clicked.connect(self.import_track)
        top.addWidget(import_btn)
        top.addStretch()
        lay.addLayout(top)

        self.info = QLabel(
            "Drop any song in. The AI detects tempo & beats, then rebuilds it as "
            "Hardstyle, Gabber, Uptempo, Rawstyle, Frenchcore…"
        )
        self.info.setWordWrap(True)
        lay.addWidget(self.info)

        # --- Target style (the "AI" choice) ---
        style_box = QGroupBox("Target Style")
        sg = QGridLayout(style_box)

        self.target = QComboBox()
        self.target.addItems(list(TARGET_STYLES.keys()))
        self.target.currentTextChanged.connect(self._on_target_changed)
        sg.addWidget(QLabel("Make it…"), 0, 0)
        sg.addWidget(self.target, 0, 1)

        self.auto_style = QCheckBox("Auto-pick style from BPM")
        self.auto_style.setChecked(True)
        sg.addWidget(self.auto_style, 1, 1)

        self.kick_preset = QComboBox()
        self.kick_preset.addItems(list(STYLE_PRESETS))
        sg.addWidget(QLabel("Kick preset"), 2, 0)
        sg.addWidget(self.kick_preset, 2, 1)

        lay.addWidget(style_box)

        # --- Controls ---
        ctrl = QGroupBox("Mix & Feel")
        cg = QGridLayout(ctrl)

        self.bpm_spin = QSpinBox()
        self.bpm_spin.setRange(100, 350)
        self.bpm_spin.setValue(150)

        self.kick_gain = QSlider(Qt.Horizontal)
        self.kick_gain.setRange(0, 150)
        self.kick_gain.setValue(95)

        self.track_gain = QSlider(Qt.Horizontal)
        self.track_gain.setRange(0, 150)
        self.track_gain.setValue(75)

        self.duck = QSlider(Qt.Horizontal)
        self.duck.setRange(0, 90)
        self.duck.setValue(45)

        self.roll = QCheckBox("Kick rolls every 4th bar")
        self.roll.setChecked(True)

        self.grit = QCheckBox("Add grit / distortion to original track")
        self.grit.setChecked(True)

        rows = [
            ("BPM (detected)", self.bpm_spin),
            ("Kick level", self.kick_gain),
            ("Track level", self.track_gain),
            ("Duck original under kicks", self.duck),
        ]
        for r, (label, ctrl_w) in enumerate(rows):
            cg.addWidget(QLabel(label), r, 0)
            cg.addWidget(ctrl_w, r, 1)
        cg.addWidget(self.roll, len(rows), 1)
        cg.addWidget(self.grit, len(rows) + 1, 1)
        lay.addWidget(ctrl)

        # --- Actions ---
        btns = QHBoxLayout()
        for text, slot, accent in [
            ("▶ BUILD & PREVIEW", self.build_and_play, True),
            ("■ STOP", self.win.engine.stop, False),
            ("EXPORT (WAV / MP3)", self.export_mix, False),
        ]:
            b = QPushButton(text)
            if accent:
                b.setObjectName("accent")
            b.clicked.connect(slot)
            btns.addWidget(b)
        lay.addLayout(btns)

        lay.addWidget(QLabel(
            "How it works: tempo & beat grid are detected → matching kicks and rolls are "
            "placed on the grid → original track is ducked under the new kicks and can "
            "get extra grit. Not a neural net — pure signal processing that still slaps."
        ))
        lay.addStretch()

        # Apply defaults for first target
        self._on_target_changed(self.target.currentText())

    # ------------------------------------------------------------------ logic
    def _on_target_changed(self, name: str) -> None:
        cfg = TARGET_STYLES.get(name)
        if not cfg:
            return
        # Prefer the style's recommended kick preset if it still exists
        preset = cfg["preset"]
        if preset in STYLE_PRESETS:
            idx = self.kick_preset.findText(preset)
            if idx >= 0:
                self.kick_preset.setCurrentIndex(idx)
        self.kick_gain.setValue(int(cfg["kick_gain"] * 100))
        self.track_gain.setValue(int(cfg["track_gain"] * 100))
        self.duck.setValue(int(cfg["duck"] * 100))
        self.roll.setChecked(bool(cfg["roll"]))

    def import_track(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import track", "",
            "Audio (*.mp3 *.wav *.flac *.ogg)",
        )
        if not path:
            return
        try:
            track = load_track(path, DEFAULT_SR)
            bpm, first = detect_tempo_and_phase(track, DEFAULT_SR)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(
                self, "Import failed",
                f"Could not read or analyse that file:\n{e}\n\n"
                "MP3 needs a recent soundfile / libsndfile build.",
            )
            return

        self.path, self.track, self.bpm, self.first_beat = path, track, bpm, first
        self.bpm_spin.setValue(int(round(bpm)))

        if self.auto_style.isChecked():
            suggested = suggest_style(bpm)
            idx = self.target.findText(suggested)
            if idx >= 0:
                self.target.setCurrentIndex(idx)

        self.info.setText(
            f"{Path(path).name}  ·  detected {bpm:.1f} BPM  ·  "
            f"first beat @ {first:.2f}s  ·  {len(track) / DEFAULT_SR:.0f}s long"
        )
        self.win.statusBar().showMessage(f"Analysed {Path(path).name} → {self.target.currentText()}")

    def _build(self, sr: int, track):
        target_name = self.target.currentText()
        cfg = TARGET_STYLES.get(target_name, TARGET_STYLES["Hardstyle"])

        # Kick + effects: prefer the one selected in this tab, fall back to main designer
        preset_name = self.kick_preset.currentText()
        if preset_name in STYLE_PRESETS:
            kick = style_kick(preset_name)
            fx = style_effects(preset_name)
        else:
            kick = self.win.kick
            fx = self.win.fx

        steps = style_steps(preset_name) if preset_name in STYLE_PRESETS else cfg["steps"]

        extra_drive = cfg["drive_boost"] if self.grit.isChecked() else 0.0
        extra_sat = cfg["sat_boost"] if self.grit.isChecked() else 0.0

        return layer_style(
            track, sr,
            float(self.bpm_spin.value()),
            self.first_beat,
            kick, fx, steps,
            kick_gain=self.kick_gain.value() / 100.0,
            track_gain=self.track_gain.value() / 100.0,
            roll_bar_end=self.roll.isChecked(),
            duck=self.duck.value() / 100.0,
            extra_drive=extra_drive,
            extra_sat=extra_sat,
        )

    def build_and_play(self) -> None:
        if self.track is None:
            self.win.statusBar().showMessage("Import a track first")
            return
        self.result = self._build(DEFAULT_SR, self.track)
        self.win.wave.set_audio(self.result)
        try:
            self.win.engine.play(self.result, DEFAULT_SR)
            self.win.statusBar().showMessage(f"Playing {self.target.currentText()} conversion")
        except RuntimeError as e:
            self.win.statusBar().showMessage(str(e))

    def export_mix(self) -> None:
        if self.path is None:
            self.win.statusBar().showMessage("Import a track first")
            return
        sr, depth = self.win._export_format()
        style_slug = self.target.currentText().lower().replace(" ", "_")
        default = f"{Path(self.path).stem}_{style_slug}.wav"
        out, _ = QFileDialog.getSaveFileName(
            self, "Export converted track", default,
            "Audio (*.wav *.mp3)",
        )
        if not out:
            return
        try:
            track = load_track(self.path, sr)
            audio = self._build(sr, track)
            write_audio(out, audio, sr, depth)
            self.win.statusBar().showMessage(f"Exported {Path(out).name}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Export failed", str(e))
