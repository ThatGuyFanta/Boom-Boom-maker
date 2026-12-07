# BOOM BOOM MAKER

A standalone kick studio for **Hardstyle, Rawstyle, Hardcore, Hard Techno and Uptempo** music.
Design kicks with advanced controls and 50+ presets, shape them with envelopes and effects,
generate patterns and rolls, layer kicks onto existing tracks, arrange into songs, then export as WAV or MP3.

No internet connection, no paid APIs, no subscriptions.

## Features

- **50+ kick presets** across Hardstyle, Rawstyle, Hardcore and Hard Techno (and more).
- **Advanced kick generator** with pitch, punch (attack/transient), tail and distortion controls,
  plus full pitch & volume envelope editors, zaag/saw blend, metallic FM, click, noise and tok.
- **Zaag kick generator** – dedicated rawstyle-style sawtooth blending and related controls.
- **Kick randomizer** – one-click randomization of kick parameters (and pattern randomness with seed).
- **AI Style Converter** – import any song (MP3/WAV/FLAC), auto-detect tempo & beats, then
  convert it into Hardstyle, Rawstyle, Gabber, Uptempo, Frenchcore, Hardcore or Hard Techno.
  Adds matching kicks + rolls, ducks the original under the new kicks, and can add grit.
- **More effects**, including clipping, saturation, screech-capable distortion/bitcrush, EQ,
  compressor, transient shaper, delay and reverb.
- **Preview kicks** (and patterns/songs) before exporting.
- **Save and load custom presets** (kick + effects as JSON) and full projects.
- **MP3 and WAV export** – choose .wav or .mp3 when saving kicks, patterns, songs or layered mixes (MP3 requires ffmpeg on PATH).
- **Song arranger** – multi-track grid to place patterns and imported samples, then export the mix.
- **Boom Boom pattern generator** – BPM 100–350, bars, density, accelerating rolls, randomness + seed.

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
