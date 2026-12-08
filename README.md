# BOOM BOOM MAKER

A standalone Windows kick studio for **Hardstyle, Rawstyle, Uptempo and Hardcore** music.
Design kicks, shape them with envelopes and effects, generate kick patterns and rolls,
arrange them into a song (and import your own WAV samples), then export everything as WAV.

No internet connection, no paid APIs, no subscriptions.

## Features

- **Kick Designer** – pitch and volume envelope editors (drag points, double-click to add,
  right-click to remove), a live waveform, and knobs for start/end pitch, pitch time, tail
  length, attack, sub, rawstyle "zaag" saw blend, metallic FM, click, noise and tok.
- **Style presets** – Hardstyle Euphoric, Rawstyle Zaag, Uptempo, Hardcore, Deep Sub,
  Metallic, Tok, Tok-Tok and Distorted Crunch. Each sets kick, effects and a default BPM.
- **Effects** – distortion/drive, saturation, bitcrusher (bit depth and downsampling), 3-band EQ,
  compressor, transient shaper, delay and reverb, all in one chain.
- **Boom Boom generator** – BPM 100–300, bar count, ghost-hit density, accelerating kick rolls,
  randomness and a seed. Same seed = same pattern. Randomize button for unexpected results.
- **Song arranger** – a 6-track × 32-bar grid. Place generated patterns, import your own WAV
  samples (vocals, loops, FX), remove clips, preview and export the whole song.
- **Hardstyle Layer** – import an MP3 or WAV, let the app find its tempo and beat grid, then layer
  hardstyle kicks (and optional kick rolls) onto those beats. The original track is kept. Export the
  mix as WAV. This is beat detection plus kick layering, not generative AI.
- **Export** – kicks, patterns and songs as WAV at 44.1 or 48 kHz, in 16-bit, 24-bit or 32-bit float.
  Presets (kick + effects) save and load as JSON; full projects save as JSON.

## Requirements

- Windows 10 or 11 (for the `.exe`), or any OS with Python 3.10+ to run from source
- Python 3.10 or newer (only needed to run from source or build the `.exe`)

## Run from source

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt   # includes soundfile for MP3 import
python main.py
```

`sounddevice` ships PortAudio with its Windows wheels, so no extra install is needed.
If no audio device is available, the app still works for designing and exporting; only
playback is disabled and the status bar says so.

## Build the standalone .exe

Double-click `build.bat`, or run it from a terminal in the project folder:

```bat
build.bat
```

The result is `dist\BoomBoomMaker.exe`. The script copies `presets\` next to it so the
bundled presets are available. To add an icon, place `assets\icon.ico` before building.

## How to use it

1. **Kick Designer** – pick a style and press *Load style*. Tweak the knobs. Drag the pitch and
   volume envelope points for custom shapes. Press *PREVIEW* to hear it.
2. **Effects** – shape drive, EQ, compression, delay and reverb. The waveform updates as you turn knobs.
3. **Boom Boom** – set BPM, bars, roll chance and seed, then press *GENERATE & PLAY*.
   *RANDOMIZE* makes a new kick, effects and pattern in one step.
4. **Song** – select a track and bar in the grid, then:
   - *ADD PATTERN AT SELECTION* places the current Boom Boom pattern (uses the song BPM).
   - *IMPORT SAMPLE AT SELECTION* brings in a WAV file (resampled to 44.1 kHz).
   - *REMOVE CLIP* deletes the clip covering the selected cell. Clips in one track cannot overlap.
   - *RENDER PREVIEW* plays the arrangement.
5. **Export** – choose sample rate and bit depth, then export the kick, pattern, or song as WAV.
   *SAVE PROJECT* stores everything (kick, effects, pattern, arrangement) in one JSON file.

## Project layout

```
main.py             entry point
audio_engine.py     low-latency playback (sounddevice), WAV load/write, resampling
kick_generator.py   kick synthesis, style presets, pattern generator
effects.py          effects chain (distortion, EQ, compressor, delay, reverb, ...)
ui/
  main_window.py    tabs, song arranger, export and project handling
  widgets.py        knobs, waveform display, envelope editors
  theme.py          dark neon stylesheet
presets/            kick + effects presets (JSON)
assets/             icon and other assets
build.bat           PyInstaller build script
requirements.txt
```

## Notes and limitations

- Kicks render in milliseconds, so every change re-renders the preview. The app does not
  stream effects in real time while you turn knobs; press PREVIEW to hear the result.
- Song clips use the current kick and effects when rendered, so changing the kick updates
  all pattern clips. Imported samples play as recorded.
- Clip gain is saved in the project file but has no on-screen control yet. To move a clip,
  remove it and add it again at the new position.
- This is a standalone application, not a VST plugin.

## License

MIT. See `LICENSE`.
