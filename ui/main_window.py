"""Main window: Kick Designer, Effects, Boom Boom generator, Song arranger and Export."""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QPushButton, QComboBox, QSlider, QSpinBox, QTableWidget, QTableWidgetItem,
    QFileDialog, QMessageBox, QGroupBox, QAbstractItemView,
)

from audio_engine import AudioEngine, DEFAULT_SR, write_audio, load_audio
from effects import EffectsSettings
from kick_generator import (
    KickParams, PatternSpec, STYLE_PRESETS, style_kick, style_effects, render_kick,
    render_pattern, pitch_curve, volume_curve, bar_seconds,
)
from ui.widgets import KnobPanel, WaveformView, EnvelopeEditor, PURPLE, BLUE

TRACKS = 6
BARS = 64

KICK_SPECS = [
    ("start_freq", "START Hz", 40, 3000, 1100, False),
    ("end_freq", "END Hz", 20, 200, 52, False),
    ("pitch_time", "PITCH s", 0.002, 0.2, 0.03, False),
    ("length", "LENGTH s", 0.05, 2.0, 0.9, False),
    ("attack_ms", "ATTACK ms", 0, 20, 0.5, False),
    ("tail", "TAIL s", 0.02, 1.5, 0.3, False),
    ("gain", "GAIN", 0, 1.5, 0.9, False),
    ("click_level", "CLICK", 0, 1, 0.3, False),
    ("click_freq", "CLICK Hz", 500, 8000, 3000, False),
    ("saw_mix", "ZAAG", 0, 1, 0, False),
    ("fm_amount", "METAL FM", 0, 3, 0, False),
    ("fm_ratio", "FM RATIO", 0.5, 8, 3.5, False),
    ("sub_level", "SUB", 0, 1, 0, False),
    ("noise_level", "NOISE", 0, 1, 0, False),
    ("tok_level", "TOK", 0, 1, 0, False),
]

FX_GROUPS = [
    ("DRIVE & CHARACTER", [
        ("drive", "DRIVE", 0, 1, 0.25, False),
        ("clip", "CLIP", 0.3, 1, 0.95, False),
        ("saturation", "SATURATION", 0, 1, 0.2, False),
        ("bits", "BITS", 8, 16, 16, True),
        ("downsample", "DOWNSAMPLE", 1, 8, 1, True),
    ]),
    ("EQUALIZER", [
        ("eq_low", "LOW dB", -12, 12, 3, False),
        ("eq_mid", "MID dB", -12, 12, -2, False),
        ("eq_mid_freq", "MID Hz", 200, 6000, 1200, False),
        ("eq_high", "HIGH dB", -12, 12, 1.5, False),
    ]),
    ("COMPRESSOR", [
        ("comp_threshold", "THRESH dB", -40, 0, -14, False),
        ("comp_ratio", "RATIO", 1, 20, 4, False),
        ("comp_attack", "ATTACK ms", 0.1, 30, 2, False),
        ("comp_release", "RELEASE ms", 5, 400, 90, False),
        ("comp_makeup", "MAKEUP dB", 0, 12, 3, False),
    ]),
    ("TRANSIENT SHAPER", [
        ("transient_attack", "PUNCH", -1, 1, 0.3, False),
        ("transient_sustain", "TAIL", -1, 1, 0, False),
    ]),
    ("DELAY", [
        ("delay_time", "TIME ms", 20, 800, 250, False),
        ("delay_feedback", "FEEDBACK", 0, 0.95, 0, False),
        ("delay_mix", "MIX", 0, 1, 0, False),
    ]),
    ("REVERB", [
        ("reverb_size", "SIZE", 0, 1, 0.2, False),
        ("reverb_decay", "DECAY", 0, 1, 0.3, False),
        ("reverb_mix", "MIX", 0, 1, 0, False),
    ]),
]

KICK_PITCH_KEYS = {"start_freq", "end_freq", "pitch_time", "length"}
KICK_VOLUME_KEYS = {"attack_ms", "tail", "length"}
INT_FX_KEYS = {"bits", "downsample"}


def app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


PRESETS_DIR = app_dir() / "presets"
AUDIO_EXPORT_FILTER = "Audio (*.wav *.mp3 *.flac *.ogg);;WAV (*.wav);;MP3 (*.mp3);;FLAC (*.flac);;OGG Vorbis (*.ogg)"


def _slider(lo: int, hi: int, value: int) -> QSlider:
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(value)
    return s


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BOOM BOOM MAKER")
        self.resize(1320, 860)
        self.engine = AudioEngine()
        self.kick: KickParams = style_kick("Hardstyle Euphoric")
        self.fx: EffectsSettings = style_effects("Hardstyle Euphoric")
        self.pattern = PatternSpec(style="Hardstyle Euphoric", bpm=150)
        self.clips: list[dict] = []
        self.last_kick = np.zeros((1, 2), dtype=np.float32)
        self.fx_panels: list[KnobPanel] = []

        self.render_timer = QTimer(self)
        self.render_timer.setSingleShot(True)
        self.render_timer.setInterval(120)
        self.render_timer.timeout.connect(self._render_preview)
        self.anim_timer = QTimer(self)
        self.anim_timer.timeout.connect(self._tick)
        self.anim_timer.start(30)
        PRESETS_DIR.mkdir(parents=True, exist_ok=True)

        self._build_ui()
        self._apply_style("Hardstyle Euphoric")

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        title = QLabel("BOOM BOOM MAKER")
        title.setObjectName("title")
        sub = QLabel("Hardstyle · Rawstyle · Uptempo · Hardcore kick studio")
        sub.setObjectName("subtitle")
        root.addWidget(title)
        root.addWidget(sub)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)
        self.tabs.addTab(self._kick_tab(), "KICK DESIGNER")
        self.tabs.addTab(self._fx_tab(), "EFFECTS")
        self.tabs.addTab(self._boom_tab(), "BOOM BOOM")
        self.tabs.addTab(self._song_tab(), "SONG")
        from ui.layer_tab import LayerTab
        self.tabs.addTab(LayerTab(self), "HARDSTYLE LAYER")
        self.tabs.addTab(self._export_tab(), "EXPORT")
        self.statusBar().showMessage("Ready")

    def _kick_tab(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        left = QVBoxLayout()
        row = QHBoxLayout()
        self.style_combo = QComboBox()
        self.style_combo.addItems(list(STYLE_PRESETS))
        load_btn = QPushButton("Load style")
        load_btn.clicked.connect(lambda: self._apply_style(self.style_combo.currentText()))
        row.addWidget(self.style_combo, 1)
        row.addWidget(load_btn)
        left.addLayout(row)
        self.kick_panel = KnobPanel(KICK_SPECS, columns=5)
        self.kick_panel.changed.connect(self._on_kick_knob)
        left.addWidget(self.kick_panel)
        left.addStretch()

        right = QVBoxLayout()
        self.wave = WaveformView()
        right.addWidget(self.wave, 3)
        self.pitch_env = EnvelopeEditor("PITCH ENVELOPE (log Hz)", 20, 2000, log_scale=True, color=PURPLE)
        self.vol_env = EnvelopeEditor("VOLUME ENVELOPE", 0.0, 1.2, color=BLUE)
        self.pitch_env.changed.connect(self._on_envelope_edit)
        self.vol_env.changed.connect(self._on_envelope_edit)
        right.addWidget(self.pitch_env, 2)
        right.addWidget(self.vol_env, 2)

        btns = QHBoxLayout()
        for text, slot in [
            ("▶ PREVIEW", self.preview_kick),
            ("■ STOP", self.engine.stop),
            ("RESET ENVELOPES", self.reset_envelopes),
            ("RANDOMIZE", self.randomize_kick),
            ("SAVE PRESET", self.save_preset),
            ("LOAD PRESET", self.load_preset),
        ]:
            b = QPushButton(text)
            b.setObjectName("accent" if text.startswith("▶") else "")
            b.clicked.connect(slot)
            btns.addWidget(b)
        right.addLayout(btns)

        lay.addLayout(left, 2)
        lay.addLayout(right, 3)
        return w

    def _fx_tab(self) -> QWidget:
        w = QWidget()
        grid = QGridLayout(w)
        for i, (name, specs) in enumerate(FX_GROUPS):
            box = QGroupBox(name.replace("&", "&&"))
            vb = QVBoxLayout(box)
            panel = KnobPanel(specs, columns=len(specs) if len(specs) <= 5 else 5)
            panel.changed.connect(self._on_fx_knob)
            self.fx_panels.append(panel)
            vb.addWidget(panel)
            grid.addWidget(box, i // 2, i % 2)
        return w

    def _boom_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        grid = QGridLayout()
        self.boom_style = QComboBox()
        self.boom_style.addItems(list(STYLE_PRESETS))
        self.boom_style.currentTextChanged.connect(self._apply_style)
        grid.addWidget(QLabel("Style"), 0, 0)
        grid.addWidget(self.boom_style, 0, 1, 1, 2)

        self.bpm_slider = _slider(100, 350, 150)
        self.bpm_label = QLabel("150 BPM")
        self.bpm_slider.valueChanged.connect(self._on_master_bpm)
        self.bars_spin = QSpinBox()
        self.bars_spin.setRange(1, 64)
        self.bars_spin.setValue(4)
        self.density_slider = _slider(0, 100, 25)
        self.roll_slider = _slider(0, 100, 50)
        self.rand_slider = _slider(0, 100, 20)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(1, 999999)
        self.seed_spin.setValue(42)
        rows = [
            ("BPM (100–350)", self.bpm_slider, self.bpm_label),
            ("Bars", self.bars_spin, None),
            ("Ghost-hit density", self.density_slider, None),
            ("Kick roll chance", self.roll_slider, None),
            ("Randomness", self.rand_slider, None),
            ("Seed", self.seed_spin, None),
        ]
        for r, (label, ctrl, extra) in enumerate(rows, start=1):
            grid.addWidget(QLabel(label), r, 0)
            grid.addWidget(ctrl, r, 1)
            if extra is not None:
                grid.addWidget(extra, r, 2)
        lay.addLayout(grid)

        btns = QHBoxLayout()
        for text, slot, name in [
            ("▶ GENERATE & PLAY", self.generate_and_play, "accent"),
            ("■ STOP", self.engine.stop, ""),
            ("RANDOMIZE", self.randomize_boom, ""),
            ("ADD TO SONG", self.add_pattern_clip, ""),
        ]:
            b = QPushButton(text)
            if name:
                b.setObjectName(name)
            b.clicked.connect(slot)
            btns.addWidget(b)
        lay.addLayout(btns)
        lay.addWidget(QLabel("Kick rolls accelerate into the end of a bar. Patterns use the kick and effects "
                             "from the Kick Designer and Effects tabs."))
        lay.addStretch()
        return w

    def _song_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        top = QHBoxLayout()
        self.song_bpm = QSpinBox()
        self.song_bpm.setRange(100, 350)
        self.song_bpm.setValue(150)
        self.song_bpm.valueChanged.connect(self._on_master_bpm)
        top.addWidget(QLabel("Song BPM"))
        top.addWidget(self.song_bpm)
        for text, slot in [
            ("ADD PATTERN AT SELECTION", self.add_pattern_clip),
            ("IMPORT SAMPLE AT SELECTION", self.add_sample_clip),
            ("REMOVE CLIP", self.remove_clip),
            ("RENDER PREVIEW", self.preview_song),
            ("CLEAR SONG", self.clear_song),
        ]:
            b = QPushButton(text)
            b.clicked.connect(slot)
            top.addWidget(b)
        lay.addLayout(top)
        self.table = QTableWidget(TRACKS, BARS)
        self.table.setVerticalHeaderLabels([f"Track {i + 1}" for i in range(TRACKS)])
        self.table.setHorizontalHeaderLabels([str(i + 1) for i in range(BARS)])
        self.table.setSelectionBehavior(QAbstractItemView.SelectItems)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.horizontalHeader().setDefaultSectionSize(64)
        lay.addWidget(self.table)
        lay.addWidget(QLabel("Select a cell (track and bar), then add a pattern or import a WAV sample. "
                             "Clips in the same track cannot overlap."))
        return w

    def _export_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        self.sr_combo = QComboBox()
        self.sr_combo.addItem("44100 Hz", 44100)
        self.sr_combo.addItem("48000 Hz", 48000)
        self.depth_combo = QComboBox()
        self.depth_combo.addItem("16-bit PCM", 16)
        self.depth_combo.addItem("24-bit PCM", 24)
        self.depth_combo.addItem("32-bit float", 32)
        self.depth_combo.setCurrentIndex(1)
        row.addWidget(QLabel("Sample rate"))
        row.addWidget(self.sr_combo)
        row.addWidget(QLabel("Bit depth"))
        row.addWidget(self.depth_combo)
        row.addStretch()
        lay.addLayout(row)
        grid = QGridLayout()
        actions = [
            ("EXPORT KICK", self.export_kick),
            ("EXPORT PATTERN", self.export_pattern),
            ("EXPORT SONG", self.export_song),
            ("SAVE PROJECT (JSON)", self.save_project),
            ("LOAD PROJECT (JSON)", self.load_project),
        ]
        for i, (text, slot) in enumerate(actions):
            b = QPushButton(text)
            b.clicked.connect(slot)
            grid.addWidget(b, i // 2, i % 2)
        lay.addLayout(grid)
        lay.addStretch()
        return w

    # ------------------------------------------------------ state syncing
    def _apply_style(self, name: str) -> None:
        self.kick = style_kick(name)
        self.fx = style_effects(name)
        preset = STYLE_PRESETS[name]
        self.pattern.style = name
        self.pattern.bpm = float(preset["bpm"])
        for combo in (self.style_combo, self.boom_style):
            combo.blockSignals(True)
            combo.setCurrentText(name)
            combo.blockSignals(False)
        self._on_master_bpm(int(preset["bpm"]))
        self._refresh_all()
        self._schedule_render()
        self.statusBar().showMessage(f"Loaded style: {name}")

    def _on_master_bpm(self, bpm: int) -> None:
        """One master BPM: the Boom Boom slider and the Song BPM always show the same value."""
        bpm = int(bpm)
        for ctrl in (self.bpm_slider, self.song_bpm):
            ctrl.blockSignals(True)
            ctrl.setValue(bpm)
            ctrl.blockSignals(False)
        self.bpm_label.setText(f"{bpm} BPM")
        self.pattern.bpm = float(bpm)
        self._schedule_render()

    def _refresh_all(self) -> None:
        self.kick_panel.set_values(self.kick.to_dict())
        for panel in self.fx_panels:
            panel.set_values(self.fx.to_dict())
        self._sync_envelopes()

    def _sync_envelopes(self) -> None:
        t = np.linspace(0.0, self.kick.length, 24)
        if self.kick.pitch_points:
            self.pitch_env.set_points(self.kick.pitch_points)
        else:
            f = pitch_curve(self.kick, t)
            self.pitch_env.set_points(list(zip(np.linspace(0, 1, 24), f)))
        if self.kick.volume_points:
            self.vol_env.set_points(self.kick.volume_points)
        else:
            g = volume_curve(self.kick, t, max(self.kick.attack_ms / 1000.0, 1.0 / DEFAULT_SR))
            self.vol_env.set_points(list(zip(np.linspace(0, 1, 24), g)))

    def _on_kick_knob(self, key: str, value: float) -> None:
        setattr(self.kick, key, value)
        if key in KICK_PITCH_KEYS:
            self.kick.pitch_points = None
        if key in KICK_VOLUME_KEYS:
            self.kick.volume_points = None
        self._sync_envelopes()
        self._schedule_render()

    def _on_fx_knob(self, key: str, value: float) -> None:
        setattr(self.fx, key, int(round(value)) if key in INT_FX_KEYS else value)
        self._schedule_render()

    def _on_envelope_edit(self) -> None:
        self.kick.pitch_points = [[float(x), float(y)] for x, y in self.pitch_env.points]
        self.kick.volume_points = [[float(x), float(y)] for x, y in self.vol_env.points]
        self._schedule_render()

    def reset_envelopes(self) -> None:
        self.kick.pitch_points = None
        self.kick.volume_points = None
        self._sync_envelopes()
        self._schedule_render()

    def _read_pattern_controls(self) -> PatternSpec:
        self.pattern.style = self.boom_style.currentText()
        self.pattern.bpm = float(self.bpm_slider.value())
        self.pattern.bars = self.bars_spin.value()
        self.pattern.density = self.density_slider.value() / 100.0
        self.pattern.roll_chance = self.roll_slider.value() / 100.0
        self.pattern.randomness = self.rand_slider.value() / 100.0
        self.pattern.seed = self.seed_spin.value()
        return self.pattern

    # ----------------------------------------------------------- playback
    def _schedule_render(self) -> None:
        self.render_timer.start()

    def _render_preview(self) -> None:
        self.last_kick = render_kick(self.kick, self.fx, DEFAULT_SR)
        self.wave.set_audio(self.last_kick)

    def preview_kick(self) -> None:
        self._render_preview()
        self._play(self.last_kick, "Playing kick")

    def generate_and_play(self) -> None:
        spec = self._read_pattern_controls()
        audio = render_pattern(spec, render_kick(self.kick, self.fx, DEFAULT_SR), DEFAULT_SR)
        self.wave.set_audio(audio)
        self._play(audio, f"Playing {spec.style} pattern at {int(spec.bpm)} BPM")

    def _play(self, audio, message: str) -> None:
        try:
            self.engine.play(audio, DEFAULT_SR)
            self.statusBar().showMessage(message)
        except RuntimeError as e:
            self.statusBar().showMessage(str(e))

    def _tick(self) -> None:
        if self.engine.is_playing():
            self.wave.set_playhead(self.engine.progress())
        else:
            self.wave.set_playhead(-1.0)

    def randomize_kick(self) -> None:
        rng = random.Random()
        k = self.kick
        k.start_freq = rng.uniform(700, 1800)
        k.end_freq = rng.uniform(40, 70)
        k.pitch_time = rng.uniform(0.01, 0.05)
        k.tail = rng.uniform(0.12, 0.45)
        k.click_level = rng.uniform(0.1, 0.6)
        k.saw_mix = rng.choice([0.0, 0.0, 0.3, 0.6, 0.9])
        k.fm_amount = rng.choice([0.0, 0.0, 0.4, 1.0])
        k.pitch_points = None
        k.volume_points = None
        self.fx.drive = rng.uniform(0.1, 0.9)
        self.fx.clip = rng.uniform(0.8, 0.95)
        self.fx.saturation = rng.uniform(0.0, 0.6)
        self.fx.bits = rng.choice([8, 10, 12, 16])
        self._refresh_all()
        self._schedule_render()
        self.statusBar().showMessage("Randomized kick and effects")

    def randomize_boom(self) -> None:
        self.randomize_kick()
        rng = random.Random()
        self.bpm_slider.setValue(rng.randint(130, 220))
        self.density_slider.setValue(rng.randint(0, 60))
        self.roll_slider.setValue(rng.randint(0, 100))
        self.rand_slider.setValue(rng.randint(0, 60))
        self.seed_spin.setValue(rng.randint(1, 999999))
        self.generate_and_play()

    # ---------------------------------------------------------------- song
    def _slot(self) -> tuple[int, int]:
        row, col = self.table.currentRow(), self.table.currentColumn()
        return (max(row, 0), max(col, 0))

    def _fits(self, track: int, bar: int, length: int, ignore: dict | None = None) -> bool:
        if bar + length > BARS:
            return False
        for c in self.clips:
            if c is ignore or c["track"] != track:
                continue
            if bar < c["bar"] + c["length"] and c["bar"] < bar + length:
                return False
        return True

    def add_pattern_clip(self) -> None:
        track, bar = self._slot()
        spec = PatternSpec.from_dict(self._read_pattern_controls().to_dict())
        spec.bpm = float(self.song_bpm.value())
        if not self._fits(track, bar, spec.bars):
            self.statusBar().showMessage("No room for a pattern there (check overlaps or the 32-bar limit)")
            return
        self.clips.append({
            "track": track, "bar": bar, "kind": "pattern", "length": spec.bars, "gain": 1.0,
            "label": f"{spec.style} {int(spec.bpm)}bpm", "spec": spec.to_dict(), "path": None,
        })
        self._refresh_table()
        self.statusBar().showMessage(f"Added pattern on track {track + 1} at bar {bar + 1}")

    def add_sample_clip(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import sample", "", "WAV files (*.wav)")
        if not path:
            return
        track, bar = self._slot()
        try:
            audio = load_audio(path, DEFAULT_SR)
        except Exception as e:  # noqa: BLE001 - show any read problem to the user
            QMessageBox.warning(self, "Import failed", f"Could not read that file:\n{e}")
            return
        length = max(1, math.ceil(len(audio) / (bar_seconds(float(self.song_bpm.value())) * DEFAULT_SR)))
        if not self._fits(track, bar, length):
            self.statusBar().showMessage("No room for that sample there")
            return
        self.clips.append({
            "track": track, "bar": bar, "kind": "sample", "length": length, "gain": 1.0,
            "label": Path(path).stem, "spec": None, "path": path,
        })
        self._refresh_table()
        self.statusBar().showMessage(f"Imported {Path(path).name} onto track {track + 1}")

    def remove_clip(self) -> None:
        track, bar = self._slot()
        for c in self.clips:
            if c["track"] == track and c["bar"] <= bar < c["bar"] + c["length"]:
                self.clips.remove(c)
                self._refresh_table()
                self.statusBar().showMessage("Clip removed")
                return
        self.statusBar().showMessage("No clip at the selected cell")

    def clear_song(self) -> None:
        self.clips.clear()
        self._refresh_table()

    def _refresh_table(self) -> None:
        self.table.clearContents()
        for c in self.clips:
            color = QColor(120, 40, 200, 170) if c["kind"] == "pattern" else QColor(30, 130, 200, 170)
            for col in range(c["bar"], c["bar"] + c["length"]):
                item = QTableWidgetItem(c["label"] if col == c["bar"] else "")
                item.setBackground(QBrush(color))
                item.setForeground(QBrush(QColor("#ffffff")))
                self.table.setItem(c["track"], col, item)

    def render_song(self, sr: int = DEFAULT_SR) -> np.ndarray | None:
        if not self.clips:
            self.statusBar().showMessage("The song is empty")
            return None
        bpm = float(self.song_bpm.value())
        sb = bar_seconds(bpm)
        total_bars = max(c["bar"] + c["length"] for c in self.clips)
        total = int(total_bars * sb * sr) + sr
        out = np.zeros((total, 2), dtype=np.float32)
        kick_audio = render_kick(self.kick, self.fx, sr)
        for c in sorted(self.clips, key=lambda c: (c["bar"], c["track"])):
            if c["kind"] == "pattern":
                spec = PatternSpec.from_dict(c["spec"])
                spec.bpm = bpm
                audio = render_pattern(spec, kick_audio, sr)
            else:
                audio = load_audio(c["path"], sr)
            audio = audio * float(c["gain"])
            off = int(c["bar"] * sb * sr)
            seg = audio[: total - off]
            out[off:off + len(seg)] += seg
        peak = float(np.max(np.abs(out)))
        if peak > 0.98:
            out *= 0.98 / peak
        return out

    def preview_song(self) -> None:
        audio = self.render_song(DEFAULT_SR)
        if audio is not None:
            self.wave.set_audio(audio)
            self._play(audio, "Playing song preview")

    # -------------------------------------------------------------- export
    def _export_format(self) -> tuple[int, int]:
        return int(self.sr_combo.currentData()), int(self.depth_combo.currentData())

    def _save_path(self, default: str, filt: str) -> str | None:
        path, _ = QFileDialog.getSaveFileName(self, "Export", default, filt)
        return path or None

    def _safe(self, fn, *args):
        try:
            fn(*args)
        except Exception as e:  # noqa: BLE001
            QMessageBox.critical(self, "Error", str(e))

    def export_kick(self) -> None:
        self._safe(self._do_export_kick)

    def _do_export_kick(self) -> None:
        sr, depth = self._export_format()
        path = self._save_path(f"{self.kick.name}.wav", AUDIO_EXPORT_FILTER)
        if not path:
            return
        write_audio(path, render_kick(self.kick, self.fx, sr), sr, depth)
        self.statusBar().showMessage(f"Exported {Path(path).name}")

    def export_pattern(self) -> None:
        self._safe(self._do_export_pattern)

    def _do_export_pattern(self) -> None:
        sr, depth = self._export_format()
        spec = self._read_pattern_controls()
        path = self._save_path(f"{spec.style} pattern.wav", AUDIO_EXPORT_FILTER)
        if not path:
            return
        audio = render_pattern(spec, render_kick(self.kick, self.fx, sr), sr)
        write_audio(path, audio, sr, depth)
        self.statusBar().showMessage(f"Exported {Path(path).name}")

    def export_song(self) -> None:
        self._safe(self._do_export_song)

    def _do_export_song(self) -> None:
        sr, depth = self._export_format()
        audio = self.render_song(sr)
        if audio is None:
            return
        path = self._save_path("song.wav", AUDIO_EXPORT_FILTER)
        if not path:
            return
        write_audio(path, audio, sr, depth)
        self.statusBar().showMessage(f"Exported {Path(path).name}")

    def save_preset(self) -> None:
        self._safe(self._do_save_preset)

    def _do_save_preset(self) -> None:
        path = self._save_path(str(PRESETS_DIR / f"{self.kick.name}.json"), "Preset (*.json)")
        if not path:
            return
        Path(path).write_text(json.dumps({"kick": self.kick.to_dict(), "effects": self.fx.to_dict()}, indent=2),
                              encoding="utf-8")
        self.statusBar().showMessage(f"Saved preset {Path(path).name}")

    def load_preset(self) -> None:
        self._safe(self._do_load_preset)

    def _do_load_preset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load preset", str(PRESETS_DIR), "Preset (*.json)")
        if not path:
            return
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.kick = KickParams.from_dict(data["kick"])
        self.fx = EffectsSettings.from_dict(data["effects"])
        self._refresh_all()
        self._schedule_render()
        self.statusBar().showMessage(f"Loaded preset {Path(path).name}")

    def save_project(self) -> None:
        self._safe(self._do_save_project)

    def _do_save_project(self) -> None:
        path = self._save_path("boom_boom_project.json", "Project (*.json)")
        if not path:
            return
        data = {
            "format": "boom-boom-maker",
            "version": 1,
            "kick": self.kick.to_dict(),
            "effects": self.fx.to_dict(),
            "pattern": self._read_pattern_controls().to_dict(),
            "song_bpm": self.song_bpm.value(),
            "clips": self.clips,
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.statusBar().showMessage(f"Saved project {Path(path).name}")

    def load_project(self) -> None:
        self._safe(self._do_load_project)

    def _do_load_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load project", "", "Project (*.json)")
        if not path:
            return
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.kick = KickParams.from_dict(data["kick"])
        self.fx = EffectsSettings.from_dict(data["effects"])
        self.pattern = PatternSpec.from_dict(data["pattern"])
        self.clips = list(data.get("clips", []))
        for combo in (self.style_combo, self.boom_style):
            combo.blockSignals(True)
            combo.setCurrentText(self.pattern.style)
            combo.blockSignals(False)
        self._on_master_bpm(int(data.get("song_bpm", self.pattern.bpm)))
        self.bars_spin.setValue(self.pattern.bars)
        self.density_slider.setValue(int(self.pattern.density * 100))
        self.roll_slider.setValue(int(self.pattern.roll_chance * 100))
        self.rand_slider.setValue(int(self.pattern.randomness * 100))
        self.seed_spin.setValue(self.pattern.seed)
        self._refresh_all()
        self._refresh_table()
        self._schedule_render()
        self.statusBar().showMessage(f"Loaded project {Path(path).name}")

    def closeEvent(self, event):
        self.engine.close()
        super().closeEvent(event)
