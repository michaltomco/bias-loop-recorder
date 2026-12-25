# BIAS Loop Recorder

A lightweight GTK4 + PipeWire per-loop dry DI recorder and take browser built for capturing clean bass/guitar DI takes against isolated song sections (e.g., for offline software re-amping and tone-matching in BIAS FX 2).

## Features

- **Scene pills (`S1`–`S4`)** in the header switch between play-along clips and show green checkmarks (`✓`) once a scene has a selected take.
- **Gapless looping playback + isolated dry DI capture**: plays the backing clip (plus optional metronome) to your headphones while recording mono 48 kHz float32 dry DI strictly from Focusrite Scarlett `Mic1__source:capture_MONO` with zero metronome bleed.
- **Waveform progress bar & drag-to-align `REC START`**: displays peak + RMS waveform of the backing clip with a live playhead. Click or drag anywhere on the waveform to align `REC START` and the 4 count-in beats, adjust BPM, or click `entry X.XXs ↺` to reset both to defaults.
- **Warm woodblock count-in & optional riff metronome**: 4-beat count-in right into `REC START` (automatically prepending silent lead-in when needed) plus an optional ongoing metronome during the riff.
- **Completed loops only**: discards unfinished partial loops on Stop, slices each completed loop from `REC START` onward, and auto-selects the latest full loop as `★ SELECTED FOR FX`.
- **Take browser**: one-click play (`▶`), optional backing mix during preview, promote any take (`Use`), or delete (`✕`).

## Requirements

- Linux with PipeWire (`pw-cat`, `pw-link`)
- Python 3 with PyGObject (GTK 4) and NumPy
- Focusrite Scarlett (or any PipeWire mono DI source — adjust `find_scarlett_mic1_port()` for other interfaces)

On Arch Linux / Omarchy:

```bash
sudo pacman -S gtk4 python-gobject python-numpy pipewire
```

## Usage

```bash
./bias_loop_recorder.py [SONG_DIR]
```

`SONG_DIR` defaults to `~/Documents/BIAS-FX2/playalong/pneuma` and should contain numbered 48 kHz WAV play-along clips (`01_intro.wav`, `02_heavy_groove.wav`, etc.) and an optional `metronome.json`:

```json
{
  "scene_01": {
    "entry_s": 2.59,
    "bpm": 112.0,
    "default_entry_s": 2.59,
    "default_bpm": 112.0,
    "count_in_beats": 4
  }
}
```

### Output layout

Takes are saved atomically under `<SONG_DIR>/takes/`:

```text
takes/
├── manifest.json
└── scene_01/
    ├── take_001.f32
    ├── take_001.wav
    ├── main.f32
    └── main.wav
```

`manifest.json` records `main_take`, `main_f32`, `main_wav`, `main_backing_offset_s`, peak/active RMS levels, and clip counts for downstream offline re-amping.

## Install to `~/.local/bin`

```bash
ln -sf "$(pwd)/bias_loop_recorder.py" ~/.local/bin/bias-loop-recorder
```
