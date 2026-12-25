#!/usr/bin/python3
"""BIAS Loop Recorder — GTK4 + PipeWire per-loop dry DI recorder & take browser.

Plays an isolated bass/guitar scene clip in a gapless loop to your headphones with
a 4-beat drumstick count-in right into the bassline entry (plus optional ongoing
metronome clicks during the riff), while simultaneously capturing pure dry DI from
Focusrite Scarlett Mic1 (capture_MONO) with zero metronome bleed.

Each completed loop saves only the active bassline portion (starting at entry) as
its own take (.f32 + .wav), auto-selecting the latest completed take for FX while
letting you audition or promote any take with a single click.
"""
import argparse
import datetime
from dataclasses import replace as dc_replace
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

import gi
gi.require_version("Gtk", "4.0")
gi.require_version("Gdk", "4.0")
from gi.repository import Gdk, GLib, Gtk

os.environ.pop("LD_PRELOAD", None)

SR = 48000
CHUNK_FRAMES = 2048  # ~42.7 ms at 48 kHz
DEFAULT_SONG_DIR = Path.home() / "Documents/BIAS-FX2/playalong/pneuma"
SONGS_DIR = Path.home() / "Documents/BIAS-FX2/songs"

_GUIDE_DIR = Path(os.environ.get("BIAS_SCENE_GUIDE_DIR", "/home/mito/Projects/bias-scene-guide"))
if _GUIDE_DIR.is_dir() and str(_GUIDE_DIR) not in sys.path:
    sys.path.insert(0, str(_GUIDE_DIR))
try:
    import gp_parser
    import tab_store
    from tab_view import TabCanvas
    _HAS_TAB_VIEW = True
except ImportError:
    gp_parser = None
    tab_store = None
    TabCanvas = None
    _HAS_TAB_VIEW = False


def slice_slots_for_window(slots: list, start_s: float, end_s: float) -> list:
    """Return timed PlaybackSlots overlapping [start_s, end_s], reindexed from 0."""
    picked = [s for s in slots if s.end_time > start_s + 0.05 and s.start_time < end_s - 0.05]
    return [dc_replace(s, slot_idx=i) for i, s in enumerate(picked)]


def find_scarlett_mic1_port() -> str:
    out = subprocess.check_output(["pw-link", "-o"], text=True).splitlines()
    ports = [p.strip() for p in out if "Scarlett" in p and "Mic1__source:capture_MONO" in p]
    if not ports:
        ports = [p.strip() for p in out if "Scarlett" in p and "capture_MONO" in p]
    if not ports:
        raise RuntimeError(
            "Focusrite Scarlett Mic1 capture_MONO port not found.\n"
            "Check that your Focusrite interface is plugged in."
        )
    return ports[0]


def load_wav_stereo_f32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        n = w.getnframes()
        raw = w.readframes(n)
    if sr != SR:
        raise RuntimeError(f"Expected {SR} Hz WAV, got {sr} Hz in {path}")
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(f"Unsupported WAV sample width {sw} in {path}")
    arr = arr.reshape(-1, ch)
    if ch == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif ch > 2:
        arr = arr[:, :2]
    return np.ascontiguousarray(arr, dtype=np.float32)


def detect_entry_and_bpm(stereo_f32: np.ndarray) -> tuple[float, float]:
    """Automatic fallback detector for songs without a metronome.json."""
    mono = stereo_f32.mean(axis=1)
    hop = 240  # 5 ms
    n_hops = len(mono) // hop
    if n_hops < 200:
        return 0.0, 110.0
    frames = mono[: n_hops * hop].reshape(n_hops, hop)
    env = np.sqrt(np.mean(frames ** 2, axis=1))
    mx = float(np.max(env)) or 1.0
    above = np.where(env > 0.15 * mx)[0]
    entry_s = float(above[0] * hop / SR) if len(above) else 0.0

    dx = np.diff(mono, prepend=mono[0])
    att = np.sqrt(np.mean(dx[: n_hops * hop].reshape(n_hops, hop) ** 2, axis=1))
    da = np.maximum(0.0, np.diff(att))
    start_h = min(len(da) - 1, int((entry_s + 0.2) * SR / hop))
    seg = da[start_h:]
    if len(seg) < int(2.0 * SR / hop):
        return round(entry_s, 3), 110.0
    ac = np.correlate(seg, seg, mode="full")[len(seg) - 1 :]
    lo, hi = int(0.35 * SR / hop), min(len(ac) - 1, int(0.85 * SR / hop))
    if hi <= lo:
        return round(entry_s, 3), 110.0
    lag = lo + int(np.argmax(ac[lo:hi]))
    bpm = round(60.0 / (lag * hop / SR), 1)
    return round(entry_s, 3), bpm


def make_stick_click(accent: bool = False, gain: float = 1.0) -> np.ndarray:
    """Synthesize a soft, warm hollow woodblock tap (~42 ms mono float32)."""
    n = int(0.042 * SR)
    t = np.arange(n, dtype=np.float32) / SR
    att_n = int(0.0025 * SR)
    attack = np.ones(n, dtype=np.float32)
    attack[:att_n] = 0.5 * (1.0 - np.cos(np.pi * np.arange(att_n) / att_n))
    f1 = 700.0 if accent else 520.0
    f2 = f1 * 1.48
    env1 = np.exp(-t * 95.0)
    env2 = np.exp(-t * 190.0)
    sig = (
        0.78 * np.sin(2.0 * np.pi * f1 * t) * env1
        + 0.22 * np.sin(2.0 * np.pi * f2 * t) * env2
    ) * attack
    lvl = (0.18 if accent else 0.12) * gain
    return (sig * lvl).astype(np.float32)


def prepare_scene_audio(scene: dict) -> dict:
    """Load backing clip, prepend silence if needed for 4 count-in sticks, and build click layers."""
    raw_backing = load_wav_stereo_f32(Path(scene["backing_wav"]))
    orig_entry_s = float(scene["entry_s"])
    bpm = float(scene["bpm"])
    count_beats = int(scene.get("count_in_beats", 4))
    beat_s = 60.0 / max(30.0, bpm)

    # Ensure there is room before entry for all count-in clicks (+ 40ms safety margin)
    need_lead_s = count_beats * beat_s + 0.04
    prefix_s = max(0.0, need_lead_s - orig_entry_s)
    prefix_frames = int(round(prefix_s * SR))
    if prefix_frames > 0:
        pad = np.zeros((prefix_frames, 2), dtype=np.float32)
        backing = np.concatenate([pad, raw_backing], axis=0)
    else:
        backing = raw_backing

    total_frames = len(backing)
    entry_frame = int(round((orig_entry_s + prefix_s) * SR))
    entry_frame = min(max(0, entry_frame), max(0, total_frames - 1))
    entry_s = entry_frame / SR
    total_s = total_frames / SR
    riff_frames = total_frames - entry_frame

    # Build stereo click overlays
    hi_ci = make_stick_click(accent=True, gain=1.0)
    lo_ci = make_stick_click(accent=False, gain=1.0)
    hi_rf = make_stick_click(accent=True, gain=0.68)
    lo_rf = make_stick_click(accent=False, gain=0.58)

    countin_overlay = np.zeros((total_frames, 2), dtype=np.float32)
    countin_times = []
    for k in range(-count_beats, 0):
        ts = entry_s + k * beat_s
        idx = int(round(ts * SR))
        if 0 <= idx and idx + len(hi_ci) < total_frames:
            clk = hi_ci if k == -count_beats else lo_ci
            countin_overlay[idx : idx + len(clk), 0] += clk
            countin_overlay[idx : idx + len(clk), 1] += clk
            countin_times.append(ts)

    riff_overlay = np.zeros((total_frames, 2), dtype=np.float32)
    riff_beat_times = []
    k = 0
    while True:
        ts = entry_s + k * beat_s
        idx = int(round(ts * SR))
        if idx + len(hi_rf) >= total_frames:
            break
        clk = hi_rf if (k % 4 == 0) else lo_rf
        riff_overlay[idx : idx + len(clk), 0] += clk
        riff_overlay[idx : idx + len(clk), 1] += clk
        riff_beat_times.append(ts)
        k += 1

    return {
        "backing": np.ascontiguousarray(backing, dtype=np.float32),
        "countin_overlay": countin_overlay,
        "riff_overlay": riff_overlay,
        "total_frames": total_frames,
        "total_s": total_s,
        "entry_frame": entry_frame,
        "entry_s": entry_s,
        "orig_entry_s": orig_entry_s,
        "prefix_s": prefix_s,
        "riff_frames": riff_frames,
        "riff_s": riff_frames / SR,
        "bpm": bpm,
        "beat_s": beat_s,
        "countin_times": countin_times,
        "riff_beat_times": riff_beat_times,
    }


def save_mono_f32_and_wav(f32_path: Path, wav_path: Path, mono: np.ndarray) -> dict:
    mono = np.ascontiguousarray(mono, dtype=np.float32)
    f32_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_f32 = f32_path.with_suffix(".f32.tmp")
    tmp_wav = wav_path.with_suffix(".wav.tmp")
    mono.tofile(str(tmp_f32))
    os.replace(tmp_f32, f32_path)

    pcm = (np.clip(mono, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(tmp_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    os.replace(tmp_wav, wav_path)

    peak = float(20.0 * np.log10(float(np.max(np.abs(mono))) + 1e-12)) if len(mono) else -99.0
    clips = int(np.sum(np.abs(mono) >= 0.999))
    win = int(0.1 * SR)
    rms_vals = []
    for i in range(0, max(1, len(mono) - win), win // 2):
        seg = mono[i : i + win]
        r = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
        if 20.0 * np.log10(r) > -55.0:
            rms_vals.append(r)
    act_rms = float(20.0 * np.log10(float(np.mean(rms_vals)) + 1e-12)) if rms_vals else -99.0
    return {
        "duration": round(len(mono) / SR, 3),
        "peak_dbfs": round(peak, 1),
        "act_rms_dbfs": round(act_rms, 1),
        "clips": clips,
    }


def discover_scenes(song_dir: Path) -> list[dict]:
    metro_path = song_dir / "metronome.json"
    metro_cfg = {}
    if metro_path.exists():
        try:
            metro_cfg = json.loads(metro_path.read_text())
        except Exception:
            metro_cfg = {}

    wavs = sorted(
        p for p in song_dir.glob("*.wav")
        if p.is_file() and not p.name.startswith(".")
    )
    scenes = []
    for idx, wav in enumerate(wavs, start=1):
        m = re.match(r"^(\d+)[_\-\s]+(.+)$", wav.stem)
        if m:
            num = int(m.group(1))
            nice = m.group(2).replace("_", " ").replace("-", " ").strip().title()
        else:
            num = idx
            nice = wav.stem.replace("_", " ").strip().title()
        key = f"scene_{num:02d}"
        with wave.open(str(wav), "rb") as w:
            dur = w.getnframes() / w.getframerate()

        if key in metro_cfg:
            entry_s = float(metro_cfg[key].get("entry_s", 0.0))
            bpm = float(metro_cfg[key].get("bpm", 110.0))
            default_entry_s = float(metro_cfg[key].get("default_entry_s", entry_s))
            default_bpm = float(metro_cfg[key].get("default_bpm", bpm))
            count_beats = int(metro_cfg[key].get("count_in_beats", 4))
            raw_ss = metro_cfg[key].get("song_start_s")
            song_start_s = round(float(raw_ss), 3) if raw_ss is not None else None
        else:
            arr = load_wav_stereo_f32(wav)
            entry_s, bpm = detect_entry_and_bpm(arr)
            default_entry_s, default_bpm = entry_s, bpm
            count_beats = 4
            song_start_s = None

        riff_dur = max(0.5, dur - entry_s)
        scenes.append({
            "key": key,
            "num": num,
            "name": nice,
            "label": f"Scene {num} — {nice} ({riff_dur:.1f}s riff · {bpm:.0f} BPM)",
            "backing_wav": str(wav),
            "duration": round(dur, 3),
            "entry_s": round(entry_s, 3),
            "bpm": round(bpm, 1),
            "default_entry_s": round(default_entry_s, 3),
            "default_bpm": round(default_bpm, 1),
            "count_in_beats": count_beats,
            "song_start_s": song_start_s,
        })
    return scenes


class ManifestStore:
    def __init__(self, song_dir: Path, scenes: list[dict]):
        self.song_dir = song_dir
        self.takes_root = song_dir / "takes"
        self.takes_root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.takes_root / "manifest.json"
        self.lock = threading.Lock()
        self.data = self._load(scenes)

    def _load(self, scenes: list[dict]) -> dict:
        if self.manifest_path.exists():
            try:
                data = json.loads(self.manifest_path.read_text())
            except Exception:
                data = {}
        else:
            data = {}
        data["song_dir"] = str(self.song_dir)
        sc_map = data.setdefault("scenes", {})
        for s in scenes:
            entry = sc_map.setdefault(s["key"], {})
            entry["num"] = s["num"]
            entry["name"] = s["name"]
            entry["backing_wav"] = s["backing_wav"]
            entry["backing_duration"] = s["duration"]
            entry["entry_s"] = s["entry_s"]
            entry["bpm"] = s["bpm"]
            takes = [t for t in entry.get("takes", []) if Path(t.get("f32", "")).exists()]
            entry["takes"] = takes
            valid_ids = {t["id"] for t in takes}
            if entry.get("main_take") not in valid_ids:
                entry["main_take"] = None
                entry["main_f32"] = None
                entry["main_wav"] = None
        self._save_unlocked(data)
        return data

    def _save_unlocked(self, data: dict):
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        os.replace(tmp, self.manifest_path)

    def get_scene_entry(self, scene_key: str) -> dict:
        with self.lock:
            return json.loads(json.dumps(self.data["scenes"][scene_key]))

    def add_take(
        self,
        scene_key: str,
        mono: np.ndarray,
        backing_offset_s: float,
    ) -> dict:
        with self.lock:
            num = 0
            for t in self.data["scenes"][scene_key]["takes"]:
                m = re.search(r"take_(\d+)", t["id"])
                if m:
                    num = max(num, int(m.group(1)))
            num += 1
            take_id = f"take_{num:03d}"
            scene_dir = self.takes_root / scene_key
            scene_dir.mkdir(parents=True, exist_ok=True)
            f32_path = scene_dir / f"{take_id}.f32"
            wav_path = scene_dir / f"{take_id}.wav"
            stats = save_mono_f32_and_wav(f32_path, wav_path, mono)

            record = {
                "id": take_id,
                "num": num,
                "f32": str(f32_path),
                "wav": str(wav_path),
                "complete": True,
                "backing_offset_s": round(backing_offset_s, 3),
                "created_at": datetime.datetime.now().strftime("%H:%M:%S"),
                **stats,
            }
            entry = self.data["scenes"][scene_key]
            entry["takes"].append(record)
            self._set_main_unlocked(scene_key, take_id)
            return record

    def _set_main_unlocked(self, scene_key: str, take_id: str):
        entry = self.data["scenes"][scene_key]
        match = next((t for t in entry["takes"] if t["id"] == take_id), None)
        if not match:
            return
        scene_dir = self.takes_root / scene_key
        main_f32 = scene_dir / "main.f32"
        main_wav = scene_dir / "main.wav"
        tmp_f32 = scene_dir / "main.f32.tmp"
        tmp_wav = scene_dir / "main.wav.tmp"
        shutil.copy2(match["f32"], tmp_f32)
        os.replace(tmp_f32, main_f32)
        if Path(match["wav"]).exists():
            shutil.copy2(match["wav"], tmp_wav)
            os.replace(tmp_wav, main_wav)
        entry["main_take"] = take_id
        entry["main_f32"] = str(main_f32)
        entry["main_wav"] = str(main_wav)
        entry["main_backing_offset_s"] = match.get("backing_offset_s", entry.get("entry_s", 0.0))
        self._save_unlocked(self.data)

    def set_main(self, scene_key: str, take_id: str):
        with self.lock:
            self._set_main_unlocked(scene_key, take_id)

    def delete_take(self, scene_key: str, take_id: str):
        with self.lock:
            entry = self.data["scenes"][scene_key]
            target = next((t for t in entry["takes"] if t["id"] == take_id), None)
            if not target:
                return
            for k in ("f32", "wav"):
                p = Path(target.get(k, ""))
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
            entry["takes"] = [t for t in entry["takes"] if t["id"] != take_id]
            if entry.get("main_take") == take_id:
                fallback = entry["takes"][-1] if entry["takes"] else None
                if fallback:
                    self._set_main_unlocked(scene_key, fallback["id"])
                    return
                else:
                    entry["main_take"] = None
                    entry["main_f32"] = None
                    entry["main_wav"] = None
                    scene_dir = self.takes_root / scene_key
                    for fn in ("main.f32", "main.wav"):
                        p = scene_dir / fn
                        if p.exists():
                            try:
                                p.unlink()
                            except OSError:
                                pass
            self._save_unlocked(self.data)


class PreviewPlayer:
    """One-click non-blocking audio preview via PipeWire pw-cat."""

    def __init__(self, on_done):
        self.on_done = on_done
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._proc = None
        self._thread = None
        self.playing_id = None

    def stop(self):
        with self._lock:
            self._stop_evt.set()
            proc = self._proc
            self._proc = None
            self.playing_id = None
        if proc and proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            proc.terminate()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.kill()

    def play_stereo(self, item_id: str, stereo_f32: np.ndarray):
        self.stop()
        self._stop_evt = threading.Event()
        stop_evt = self._stop_evt
        self.playing_id = item_id

        def worker():
            proc = None
            try:
                node = f"bias_loop_prev_{os.getpid()}"
                proc = subprocess.Popen(
                    [
                        "pw-cat", "--playback", "--raw", "--format=f32",
                        f"--rate={SR}", "--channels=2", "--latency=20ms",
                        "-P", f"node.name={node}", "-",
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                with self._lock:
                    if stop_evt.is_set():
                        proc.terminate()
                        return
                    self._proc = proc
                n = len(stereo_f32)
                pos = 0
                while pos < n and not stop_evt.is_set():
                    end = min(n, pos + CHUNK_FRAMES)
                    try:
                        proc.stdin.write(stereo_f32[pos:end].tobytes())
                        proc.stdin.flush()
                    except BrokenPipeError:
                        break
                    pos = end
                try:
                    proc.stdin.close()
                except Exception:
                    pass
                if not stop_evt.is_set():
                    proc.wait(timeout=4)
            except Exception:
                pass
            finally:
                if proc and proc.poll() is None:
                    proc.terminate()
                with self._lock:
                    if self.playing_id == item_id:
                        self.playing_id = None
                        self._proc = None
                GLib.idle_add(self.on_done, item_id)

        self._thread = threading.Thread(target=worker, daemon=True)
        self._thread.start()


class LoopRecorderEngine:
    """Gapless backing+metronome loop playback & entry-aligned Scarlett Mic1 dry DI capture."""

    def __init__(self, store: ManifestStore, callbacks: dict):
        self.store = store
        self.cb = callbacks
        self.backing_volume = 0.80
        self.count_in_enabled = True
        self.riff_click_enabled = False
        self._stop_evt = threading.Event()
        self._running = False
        self._rec_proc = None
        self._play_proc = None
        self._linked = None

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self, scene: dict, prep: dict):
        if self._running:
            return
        self._stop_evt.clear()
        self._running = True
        t = threading.Thread(target=self._run_session, args=(scene, prep), daemon=True)
        t.start()

    def stop(self):
        self._stop_evt.set()
        for proc in (self._play_proc, self._rec_proc):
            if proc and proc.poll() is None:
                try:
                    if proc.stdin:
                        proc.stdin.close()
                except Exception:
                    pass
                proc.terminate()

    def _run_session(self, scene: dict, prep: dict):
        scene_key = scene["key"]
        rec_proc = None
        play_proc = None
        linked = None
        completed_in_session = 0
        last_completed_id = None
        error_msg = None

        try:
            backing = prep["backing"]
            ci_ov = prep["countin_overlay"]
            rf_ov = prep["riff_overlay"]
            total_frames = prep["total_frames"]
            entry_frame = prep["entry_frame"]
            orig_entry_s = prep["orig_entry_s"]

            di_port = find_scarlett_mic1_port()
            pid = os.getpid()
            rec_node = f"bias_loop_rec_{pid}"
            play_node = f"bias_loop_play_{pid}"

            rec_proc = subprocess.Popen(
                [
                    "pw-cat", "--record", "--raw", "--format=f32",
                    f"--rate={SR}", "--channels=1", "--latency=20ms",
                    "-P", f"node.name={rec_node} stream.capture.sink=false node.autoconnect=false",
                    "-",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            self._rec_proc = rec_proc

            in_port = None
            for _ in range(80):
                if self._stop_evt.is_set():
                    break
                ins = subprocess.check_output(["pw-link", "-i"], text=True).splitlines()
                matches = [p.strip() for p in ins if p.strip().startswith(rec_node + ":")]
                if matches:
                    in_port = matches[0]
                    break
                time.sleep(0.05)

            if self._stop_evt.is_set():
                return
            if not in_port:
                raise RuntimeError("Timed out waiting for PipeWire DI recorder port.")

            subprocess.run(["pw-link", di_port, in_port], check=True)
            linked = (di_port, in_port)
            self._linked = linked

            rec_fd = rec_proc.stdout.fileno()
            first = os.read(rec_fd, 4096)
            if not first or self._stop_evt.is_set():
                return

            play_proc = subprocess.Popen(
                [
                    "pw-cat", "--playback", "--raw", "--format=f32",
                    f"--rate={SR}", "--channels=2", "--latency=20ms",
                    "-P", f"node.name={play_node}", "-",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._play_proc = play_proc

            GLib.idle_add(self.cb["on_started"], scene_key, prep["total_s"], prep["entry_s"])

            def mix_slice(a: int, b: int) -> np.ndarray:
                out = backing[a:b] * self.backing_volume
                if self.count_in_enabled:
                    out = out + ci_ov[a:b]
                if self.riff_click_enabled:
                    out = out + rf_ov[a:b]
                return np.clip(out, -0.98, 0.98).astype(np.float32)

            def play_worker():
                pos = 0
                while not self._stop_evt.is_set():
                    rem = total_frames - pos
                    if rem >= CHUNK_FRAMES:
                        blk = mix_slice(pos, pos + CHUNK_FRAMES)
                        pos += CHUNK_FRAMES
                        if pos >= total_frames:
                            pos = 0
                    else:
                        p1 = mix_slice(pos, total_frames)
                        need = CHUNK_FRAMES - rem
                        p2 = mix_slice(0, need)
                        blk = np.concatenate([p1, p2], axis=0)
                        pos = need
                    try:
                        play_proc.stdin.write(blk.tobytes())
                        play_proc.stdin.flush()
                    except (BrokenPipeError, ValueError, OSError):
                        break
                try:
                    play_proc.stdin.close()
                except Exception:
                    pass

            pt = threading.Thread(target=play_worker, daemon=True)
            pt.start()

            buf_chunks = []
            buf_samples = 0
            leftover_bytes = b""
            loop_num = 1
            last_ui = 0.0

            while not self._stop_evt.is_set():
                try:
                    raw = os.read(rec_fd, CHUNK_FRAMES * 4)
                except OSError:
                    break
                if not raw:
                    break
                data_bytes = leftover_bytes + raw
                usable = (len(data_bytes) // 4) * 4
                leftover_bytes = data_bytes[usable:]
                if usable == 0:
                    continue
                samples = np.frombuffer(data_bytes[:usable], dtype=np.float32).copy()

                now = time.monotonic()
                if now - last_ui >= 0.045:
                    last_ui = now
                    pk = float(20.0 * np.log10(float(np.max(np.abs(samples))) + 1e-12))
                    rms = float(20.0 * np.log10(float(np.sqrt(np.mean(samples ** 2))) + 1e-12))
                    pos_s = buf_samples / SR
                    GLib.idle_add(
                        self.cb["on_progress"],
                        loop_num,
                        pos_s,
                        prep["total_s"],
                        prep["entry_s"],
                        pk,
                        rms,
                    )

                buf_chunks.append(samples)
                buf_samples += len(samples)

                while buf_samples >= total_frames:
                    merged = np.concatenate(buf_chunks)
                    full_loop = merged[:total_frames]
                    rem_arr = merged[total_frames:]
                    buf_chunks = [rem_arr] if len(rem_arr) else []
                    buf_samples = len(rem_arr)

                    # Save ONLY the active bassline starting right at entry_frame!
                    riff_take = full_loop[entry_frame:]
                    rec = self.store.add_take(
                        scene_key=scene_key,
                        mono=riff_take,
                        backing_offset_s=orig_entry_s,
                    )
                    completed_in_session += 1
                    last_completed_id = rec["id"]
                    loop_num += 1
                    GLib.idle_add(self.cb["on_take_saved"], scene_key, rec)

            pt.join(timeout=1.5)
            # Discard any unfinished partial loop on Stop — save only completed loops.

        except Exception as e:
            error_msg = str(e)
        finally:
            if linked:
                subprocess.run(["pw-link", "-d", linked[0], linked[1]], stderr=subprocess.DEVNULL)
            for proc in (play_proc, rec_proc):
                if proc and proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
            self._linked = None
            self._play_proc = None
            self._rec_proc = None
            self._running = False
            GLib.idle_add(
                self.cb["on_stopped"],
                scene_key,
                completed_in_session,
                last_completed_id,
                error_msg,
            )


class WaveformWidget(Gtk.DrawingArea):
    """Crisp Cairo waveform of the isolated bass clip with draggable REC START & live playhead."""

    def __init__(self, on_entry_preview=None, on_entry_commit=None):
        super().__init__()
        self.set_content_height(114)
        self.set_hexpand(True)
        self.add_css_class("wave-box")
        self._on_entry_preview = on_entry_preview
        self._on_entry_commit = on_entry_commit
        self._peaks = np.zeros(600, dtype=np.float32)
        self._rms = np.zeros(600, dtype=np.float32)
        self._duration = 1.0
        self._entry_s = 0.0
        self._prefix_s = 0.0
        self._beat_s = 60.0 / 112.0
        self._count_beats = 4
        self._countin_times: list[float] = []
        self._riff_beat_times: list[float] = []
        self._show_countin = True
        self._show_riff_beats = False
        self._progress = 0.0
        self._mode = "idle"  # "idle", "countin", "recording", "playing"
        self._drag_enabled = True
        self._dragging = False
        self._drag_start_x = 0.0
        self.set_draw_func(self._on_draw)
        self.set_cursor_from_name("ew-resize")

        drag = Gtk.GestureDrag.new()
        drag.connect("drag-begin", self._on_drag_begin)
        drag.connect("drag-update", self._on_drag_update)
        drag.connect("drag-end", self._on_drag_end)
        self.add_controller(drag)

    def set_drag_enabled(self, enabled: bool):
        self._drag_enabled = enabled
        self.set_cursor_from_name("ew-resize" if enabled else "default")

    def _x_to_entry_s(self, x: float) -> float:
        w = max(1.0, float(self.get_width()))
        sec = (x / w) * self._duration
        # Keep within original audio bounds [prefix_s .. duration - 1.0]
        return min(max(self._prefix_s, sec), max(self._prefix_s, self._duration - 1.0))

    def _update_entry_live(self, new_entry_s: float):
        self._entry_s = new_entry_s
        self._countin_times = [
            new_entry_s + k * self._beat_s
            for k in range(-self._count_beats, 0)
            if new_entry_s + k * self._beat_s >= 0.0
        ]
        beats = []
        k = 0
        while True:
            ts = new_entry_s + k * self._beat_s
            if ts >= self._duration:
                break
            beats.append(ts)
            k += 1
        self._riff_beat_times = beats
        self.queue_draw()
        if self._on_entry_preview:
            self._on_entry_preview(max(0.0, new_entry_s - self._prefix_s))

    def _on_drag_begin(self, _gesture, start_x, _start_y):
        if not self._drag_enabled:
            return
        self._dragging = True
        self._drag_start_x = start_x
        self._update_entry_live(self._x_to_entry_s(start_x))

    def _on_drag_update(self, _gesture, offset_x, _offset_y):
        if not self._dragging or not self._drag_enabled:
            return
        self._update_entry_live(self._x_to_entry_s(self._drag_start_x + offset_x))

    def _on_drag_end(self, _gesture, offset_x, _offset_y):
        if not self._dragging:
            return
        self._dragging = False
        final_s = self._x_to_entry_s(self._drag_start_x + offset_x)
        orig_entry_s = round(max(0.0, final_s - self._prefix_s), 3)
        if self._on_entry_commit:
            self._on_entry_commit(orig_entry_s)

    def set_prepared_audio(self, prep: dict):
        mono = prep["backing"].mean(axis=1)
        n = len(mono)
        bins = 600
        if n < bins:
            self._peaks = np.zeros(bins, dtype=np.float32)
            self._rms = np.zeros(bins, dtype=np.float32)
        else:
            step = n // bins
            trimmed = mono[: step * bins].reshape(bins, step)
            peaks = np.max(np.abs(trimmed), axis=1)
            rms = np.sqrt(np.mean(trimmed ** 2, axis=1))
            mx = float(np.max(peaks)) or 1.0
            self._peaks = (peaks / mx).astype(np.float32)
            self._rms = (rms / mx).astype(np.float32)
        self._duration = max(0.01, float(prep["total_s"]))
        self._entry_s = float(prep["entry_s"])
        self._prefix_s = float(prep["prefix_s"])
        self._beat_s = float(prep["beat_s"])
        self._count_beats = max(1, len(prep["countin_times"]) or 4)
        self._countin_times = list(prep["countin_times"])
        self._riff_beat_times = list(prep["riff_beat_times"])
        self._progress = 0.0
        self.queue_draw()

    def set_markers_visible(self, show_countin: bool, show_riff_beats: bool):
        self._show_countin = show_countin
        self._show_riff_beats = show_riff_beats
        self.queue_draw()

    def set_playhead(self, progress: float, mode: str):
        self._progress = min(1.0, max(0.0, float(progress)))
        self._mode = mode
        self.queue_draw()

    def _on_draw(self, _area, cr, width, height):
        # Background
        cr.set_source_rgb(0.055, 0.067, 0.086)
        cr.rectangle(0, 0, width, height)
        cr.fill()

        pad_b = 16
        wave_h = max(10, height - pad_b)
        mid_y = wave_h / 2.0
        amp_h = (wave_h / 2.0) - 8.0
        dur = self._duration

        # Subtle shading of the pre-entry count-in zone (not saved in take)
        ex = (self._entry_s / dur) * width
        if ex > 1.0:
            cr.set_source_rgba(1.0, 0.78, 0.25, 0.05)
            cr.rectangle(0, 0, ex, wave_h)
            cr.fill()

        # Vertical 2-second grid lines + time labels
        step_s = 2 if dur <= 32 else 5
        cr.select_font_face("Sans", 0, 0)
        cr.set_font_size(10)
        t = 0
        while t <= dur:
            x = (t / dur) * width
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.06)
            cr.set_line_width(1.0)
            cr.move_to(x + 0.5, 0)
            cr.line_to(x + 0.5, wave_h)
            cr.stroke()
            if x < width - 22:
                cr.set_source_rgba(0.62, 0.67, 0.76, 0.75)
                cr.move_to(x + 3, height - 4)
                cr.show_text(f"{t}s")
            t += step_s

        # Optional faint beat ticks during riff when "Metronome with bassline" is enabled
        if self._show_riff_beats:
            for idx_b, bt in enumerate(self._riff_beat_times):
                bx = (bt / dur) * width
                alpha = 0.22 if (idx_b % 4 == 0) else 0.10
                cr.set_source_rgba(0.98, 0.75, 0.14, alpha)
                cr.set_line_width(1.0)
                cr.move_to(bx, 0)
                cr.line_to(bx, wave_h)
                cr.stroke()

        # Center line
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.10)
        cr.set_line_width(1.0)
        cr.move_to(0, mid_y)
        cr.line_to(width, mid_y)
        cr.stroke()

        # Played region tint
        px = self._progress * width
        if self._mode != "idle" and px > 0:
            if self._mode == "countin":
                cr.set_source_rgba(0.96, 0.62, 0.04, 0.16)
            elif self._mode == "recording":
                cr.set_source_rgba(0.94, 0.27, 0.27, 0.13)
            else:
                cr.set_source_rgba(0.22, 0.74, 0.97, 0.13)
            cr.rectangle(0, 0, px, wave_h)
            cr.fill()

        # Waveform bars (peak outer + RMS inner core)
        bins = len(self._peaks)
        bar_w = max(1.0, width / bins)
        for i in range(bins):
            x = (i / bins) * width
            played = self._mode != "idle" and x <= px
            in_leadin = x < ex
            pk_h = float(self._peaks[i]) * amp_h
            rm_h = float(self._rms[i]) * amp_h
            if pk_h < 0.6:
                continue
            if played:
                if self._mode == "countin":
                    cr.set_source_rgba(0.98, 0.75, 0.24, 0.45)
                elif self._mode == "recording":
                    cr.set_source_rgba(0.97, 0.44, 0.44, 0.48)
                else:
                    cr.set_source_rgba(0.38, 0.78, 0.98, 0.48)
            elif in_leadin:
                cr.set_source_rgba(0.55, 0.60, 0.70, 0.30)
            else:
                cr.set_source_rgba(0.38, 0.65, 0.98, 0.40)
            cr.rectangle(x, mid_y - pk_h, max(1.0, bar_w * 0.9), pk_h * 2.0)
            cr.fill()

            if rm_h >= 0.6:
                if played:
                    if self._mode == "countin":
                        cr.set_source_rgba(0.99, 0.83, 0.40, 0.85)
                    elif self._mode == "recording":
                        cr.set_source_rgba(0.99, 0.65, 0.65, 0.90)
                    else:
                        cr.set_source_rgba(0.56, 0.87, 1.0, 0.90)
                elif in_leadin:
                    cr.set_source_rgba(0.62, 0.67, 0.78, 0.55)
                else:
                    cr.set_source_rgba(0.58, 0.77, 0.99, 0.88)
                cr.rectangle(x, mid_y - rm_h, max(1.0, bar_w * 0.9), rm_h * 2.0)
                cr.fill()

        # 4 count-in stick markers (amber "1 2 3 4")
        if self._show_countin and self._countin_times:
            cr.set_font_size(10)
            for idx_c, ct in enumerate(self._countin_times, start=1):
                cx = (ct / dur) * width
                is_one = idx_c == 1
                cr.set_source_rgba(0.98, 0.75, 0.14, 0.90 if is_one else 0.65)
                cr.set_line_width(1.6 if is_one else 1.1)
                cr.move_to(cx, 0)
                cr.line_to(cx, wave_h)
                cr.stroke()
                cr.move_to(cx + 3, 11)
                cr.show_text(str(idx_c))

        # Bassline entry / recording start marker (green dashed + grab triangle)
        if ex >= 0.0:
            cr.save()
            cr.set_dash([3.0, 3.0])
            cr.set_source_rgba(0.20, 0.83, 0.60, 0.95 if self._dragging else 0.85)
            cr.set_line_width(2.0 if self._dragging else 1.6)
            cr.move_to(ex, 0)
            cr.line_to(ex, wave_h)
            cr.stroke()
            cr.restore()
            # Small top grab handle triangle
            cr.set_source_rgba(0.20, 0.83, 0.60, 0.95)
            cr.move_to(ex - 5, 0)
            cr.line_to(ex + 5, 0)
            cr.line_to(ex, 7)
            cr.close_path()
            cr.fill()
            cr.set_source_rgba(0.43, 0.91, 0.72, 0.95)
            cr.set_font_size(10)
            cr.move_to(min(ex + 6, width - 64), 11)
            cr.show_text("REC START")

        # Moving playhead line
        if self._mode != "idle":
            if self._mode == "countin":
                cr.set_source_rgb(0.98, 0.75, 0.14)
            elif self._mode == "recording":
                cr.set_source_rgb(0.98, 0.30, 0.30)
            else:
                cr.set_source_rgb(0.22, 0.74, 0.97)
            cr.set_line_width(2.2)
            cr.move_to(px, 0)
            cr.line_to(px, wave_h)
            cr.stroke()


CSS = """
window {
    background-color: #14161b;
    color: #e6e9ef;
}
.title-lbl {
    font-size: 16px;
    font-weight: 700;
    color: #f3f5f8;
}
.sub-lbl {
    font-size: 12px;
    color: #939bb0;
}
.card {
    background-color: #1c2028;
    border: 1px solid #2b3140;
    border-radius: 10px;
    padding: 12px;
}
.pill {
    font-size: 11px;
    font-weight: 700;
    min-height: 0;
    min-width: 0;
    padding: 4px 10px;
    border-radius: 999px;
    background-image: none;
    background-color: #252a36;
    color: #8c95aa;
    border: 1px solid #32394a;
}
.pill:hover {
    background-color: #2f3646;
    color: #e6e9ef;
}
.pill-ready {
    background-color: #193529;
    color: #6ee7b7;
    border-color: #285c45;
}
.pill-ready:hover {
    background-color: #214536;
}
.pill-active {
    border-color: #60a5fa;
    color: #dbeafe;
    box-shadow: inset 0 0 0 1px #60a5fa;
}
.bpm-pill {
    font-size: 11px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 6px;
    background-image: none;
    background-color: #262319;
    color: #fcd34d;
    border: 1px solid #4d411c;
}
.bpm-pill:hover {
    background-color: #3a3320;
    border-color: #d97706;
}
.rec-btn {
    font-size: 18px;
    font-weight: 700;
    padding: 10px 18px;
    border-radius: 9px;
    background-image: none;
    background-color: #2563eb;
    color: #ffffff;
    border: 1px solid #3b82f6;
}
.rec-btn:hover {
    background-color: #1d4ed8;
}
.rec-btn-live {
    background-color: #dc2626;
    border-color: #f87171;
}
.rec-btn-live:hover {
    background-color: #b91c1c;
}
.clip-btn {
    font-size: 16px;
    font-weight: 700;
    min-width: 58px;
    padding: 10px 14px;
    border-radius: 9px;
}
.take-row {
    background-color: #181b22;
    border: 1px solid #282e3b;
    border-radius: 8px;
    padding: 8px 10px;
}
.take-row-main {
    background-color: #192522;
    border-color: #2e6b53;
}
.main-badge {
    font-size: 11px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 6px;
    background-color: #166534;
    color: #bbf7d0;
}
.small-btn {
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 12px;
    font-weight: 600;
}
.play-btn-active {
    background-image: none;
    background-color: #0284c7;
    color: #ffffff;
}
.danger-btn {
    padding: 4px 8px;
    font-size: 12px;
    color: #f87171;
}
.meter-bar trough {
    min-height: 8px;
    border-radius: 4px;
    background-color: #0f1115;
}
.meter-bar progress {
    min-height: 8px;
    border-radius: 4px;
    background-color: #34d399;
}
.meter-hot progress {
    background-color: #fbbf24;
}
.meter-clip progress {
    background-color: #ef4444;
}
.wave-box {
    border: 1px solid #2b3140;
    border-radius: 7px;
}
.tab-scroll {
    border: 1px solid #2b3140;
    border-radius: 7px;
    background-color: #161616;
}
.tab-dd button {
    font-size: 11px;
    padding: 3px 8px;
    min-height: 0;
}
"""


class LoopRecorderWindow(Gtk.ApplicationWindow):
    def __init__(self, app: Gtk.Application, song_dir: Path):
        super().__init__(application=app, title="BIAS Loop Recorder")
        self.song_dir = song_dir
        self.scenes = discover_scenes(song_dir)
        if not self.scenes:
            raise RuntimeError(f"No .wav play-along clips found in {song_dir}")
        self.store = ManifestStore(song_dir, self.scenes)
        self.current_idx = 0
        self.prep_cache: dict[str, dict] = {}
        self._tab_score = None
        self._tab_slots = []
        self._tab_part_idx = 0
        self._tab_loaded_sig = None
        self._tab_collapsed = False
        self._updating_tab_dd = False
        self._load_song_tab()

        self.player = PreviewPlayer(on_done=self._on_preview_done)
        self.engine = LoopRecorderEngine(
            store=self.store,
            callbacks={
                "on_started": self._on_rec_started,
                "on_progress": self._on_rec_progress,
                "on_take_saved": self._on_take_saved,
                "on_stopped": self._on_rec_stopped,
            },
        )

        has_timed_tab = self._tab_score is not None and any(
            s.get("song_start_s") is not None for s in self.scenes
        )
        if has_timed_tab:
            self.set_default_size(760, 840)
        else:
            self.set_default_size(640, 640)
        self.connect("close-request", self._on_close)

        # Smooth 30fps playhead animation state
        self._anim_mode = "idle"  # "idle", "rec_loop", "playing_full", "playing_riff"
        self._anim_anchor_t = 0.0
        self._anim_anchor_pos = 0.0
        self._anim_total_s = 1.0
        self._anim_entry_s = 0.0
        GLib.timeout_add(33, self._on_anim_tick)

        provider = Gtk.CssProvider()
        provider.load_from_data(CSS.encode())
        Gtk.StyleContext.add_provider_for_display(
            Gdk.Display.get_default(),
            provider,
            Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION,
        )

        self._build_ui()
        self._refresh_all()

    def _current_scene(self) -> dict:
        return self.scenes[self.current_idx]

    def _get_prep(self, scene: dict) -> dict:
        k = scene["key"]
        if k not in self.prep_cache:
            self.prep_cache[k] = prepare_scene_audio(scene)
        return self.prep_cache[k]

    def _build_ui(self):
        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        root.set_margin_top(14)
        root.set_margin_bottom(14)
        root.set_margin_start(14)
        root.set_margin_end(14)
        self.set_child(root)

        # Header + 4 clickable scene selector pills
        hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        song_title = self.song_dir.name.replace("_", " ").replace("-", " ").title()
        t_lbl = Gtk.Label(label=f"BIAS Loop Recorder — {song_title}", xalign=0)
        t_lbl.add_css_class("title-lbl")
        t_lbl.set_hexpand(True)
        hdr.append(t_lbl)

        self.pills_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self.pills_box.set_valign(Gtk.Align.CENTER)
        self.scene_pills = {}
        for idx, s in enumerate(self.scenes):
            p = Gtk.Button(label=f"S{s['num']}")
            p.add_css_class("pill")
            p.set_tooltip_text(s["label"])
            p.connect("clicked", lambda _b, i=idx: self._on_scene_selected(i))
            self.scene_pills[s["key"]] = p
            self.pills_box.append(p)
        hdr.append(self.pills_box)
        root.append(hdr)

        # Transport & waveform card
        tr_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        tr_card.add_css_class("card")

        btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.rec_btn = Gtk.Button(label="●")
        self.rec_btn.add_css_class("rec-btn")
        self.rec_btn.set_hexpand(True)
        self.rec_btn.set_tooltip_text("Record / Stop loop")
        self.rec_btn.connect("clicked", self._on_record_toggle)
        btn_row.append(self.rec_btn)

        self.backing_play_btn = Gtk.Button(label="▶")
        self.backing_play_btn.add_css_class("clip-btn")
        self.backing_play_btn.set_tooltip_text("Play / Stop backing clip with count-in")
        self.backing_play_btn.connect("clicked", self._on_preview_backing)
        btn_row.append(self.backing_play_btn)
        tr_card.append(btn_row)

        lp_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.loop_lbl = Gtk.Label(label="Ready — click ● to record", xalign=0)
        self.loop_lbl.set_hexpand(True)
        self.time_lbl = Gtk.Label(label="00:00.0 / 00:00.0", xalign=1)
        self.time_lbl.add_css_class("sub-lbl")
        lp_row.append(self.loop_lbl)
        lp_row.append(self.time_lbl)
        tr_card.append(lp_row)

        self.waveform = WaveformWidget(
            on_entry_preview=self._on_waveform_entry_preview,
            on_entry_commit=self._on_waveform_entry_commit,
        )
        self.waveform.set_tooltip_text("Click or drag anywhere on the waveform to align REC START & count-in")
        tr_card.append(self.waveform)

        # Metronome controls row
        met_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        self.countin_chk = Gtk.CheckButton(label="Count-in (4 sticks)")
        self.countin_chk.set_active(True)
        self.countin_chk.connect("toggled", self._on_metronome_toggled)
        met_row.append(self.countin_chk)

        self.riff_click_chk = Gtk.CheckButton(label="Metronome with bassline")
        self.riff_click_chk.set_active(False)
        self.riff_click_chk.connect("toggled", self._on_metronome_toggled)
        met_row.append(self.riff_click_chk)

        spacer = Gtk.Box()
        spacer.set_hexpand(True)
        met_row.append(spacer)

        bpm_lbl = Gtk.Label(label="BPM:")
        bpm_lbl.add_css_class("sub-lbl")
        met_row.append(bpm_lbl)

        self._updating_bpm_ui = False
        self.bpm_spin = Gtk.SpinButton.new_with_range(50.0, 220.0, 1.0)
        self.bpm_spin.set_digits(1)
        self.bpm_spin.set_value(112.0)
        self.bpm_spin.set_width_chars(5)
        self.bpm_spin.connect("value-changed", self._on_bpm_changed)
        met_row.append(self.bpm_spin)

        self.bpm_pill = Gtk.Button(label="entry 2.59s ↺")
        self.bpm_pill.add_css_class("bpm-pill")
        self.bpm_pill.set_tooltip_text("Click to reset REC START & BPM to AI default")
        self.bpm_pill.connect("clicked", self._on_reset_entry_default)
        met_row.append(self.bpm_pill)
        tr_card.append(met_row)

        # Live DI level meter bar
        self.meter_bar = Gtk.ProgressBar()
        self.meter_bar.add_css_class("meter-bar")
        tr_card.append(self.meter_bar)

        # Backing volume slider
        v_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        v_lbl = Gtk.Label(label="Backing Volume:")
        v_lbl.add_css_class("sub-lbl")
        self.vol_scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0, 100, 1)
        self.vol_scale.set_value(80)
        self.vol_scale.set_draw_value(False)
        self.vol_scale.set_hexpand(True)
        self.vol_scale.connect("value-changed", self._on_vol_changed)
        self.vol_val_lbl = Gtk.Label(label="80%", xalign=1)
        self.vol_val_lbl.add_css_class("sub-lbl")
        self.vol_val_lbl.set_width_chars(4)
        v_row.append(v_lbl)
        v_row.append(self.vol_scale)
        v_row.append(self.vol_val_lbl)
        tr_card.append(v_row)

        root.append(tr_card)

        # Optional per-scene tablature card (reusing TabCanvas from bias-scene-guide)
        self.tab_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.tab_card.add_css_class("card")
        self.tab_hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.tab_hdr_lbl = Gtk.Label(label="Tab", xalign=0)
        self.tab_hdr_lbl.add_css_class("sub-lbl")
        self.tab_hdr_lbl.set_hexpand(True)
        self.tab_hdr.append(self.tab_hdr_lbl)

        self.tab_part_dd = None
        self.tab_toggle_btn = None
        self.tab_scroll = None
        self.tab_canvas = None
        if _HAS_TAB_VIEW and self._tab_score is not None:
            part_labels = []
            for p in self._tab_score.parts:
                tun = gp_parser.format_tuning_short(p.tuning_labels) if p.is_fretted and p.tuning_labels else ""
                part_labels.append(f"{p.name} ({tun})" if tun else p.name)
            self.tab_part_dd = Gtk.DropDown.new_from_strings(part_labels)
            self.tab_part_dd.add_css_class("tab-dd")
            self._updating_tab_dd = True
            self.tab_part_dd.set_selected(self._tab_part_idx)
            self._updating_tab_dd = False
            self.tab_part_dd.connect("notify::selected", self._on_tab_part_changed)
            self.tab_hdr.append(self.tab_part_dd)

            self.tab_toggle_btn = Gtk.Button(label="Hide")
            self.tab_toggle_btn.add_css_class("small-btn")
            self.tab_toggle_btn.connect("clicked", self._on_tab_toggle_clicked)
            self.tab_hdr.append(self.tab_toggle_btn)

            self.tab_card.append(self.tab_hdr)

            self.tab_scroll = Gtk.ScrolledWindow()
            self.tab_scroll.add_css_class("tab-scroll")
            self.tab_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
            self.tab_scroll.set_min_content_height(190)
            self.tab_scroll.set_max_content_height(265)
            self.tab_scroll.set_propagate_natural_height(True)
            self.tab_canvas = TabCanvas(on_seek=None)
            self.tab_canvas.attach_scroll_window(self.tab_scroll)
            self.tab_canvas.set_auto_follow(True)
            self.tab_scroll.set_child(self.tab_canvas)
            self.tab_card.append(self.tab_scroll)
        self.tab_card.set_visible(False)
        root.append(self.tab_card)

        # Takes list card
        tk_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        tk_card.add_css_class("card")
        tk_card.set_vexpand(True)

        tk_hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self.takes_hdr_lbl = Gtk.Label(label="Looped Recordings", xalign=0)
        self.takes_hdr_lbl.set_hexpand(True)
        self.takes_hdr_lbl.add_css_class("title-lbl")
        self.mix_chk = Gtk.CheckButton(label="Mix backing in preview")
        self.mix_chk.set_active(False)
        tk_hdr.append(self.takes_hdr_lbl)
        tk_hdr.append(self.mix_chk)
        tk_card.append(tk_hdr)

        scroll = Gtk.ScrolledWindow()
        scroll.set_vexpand(True)
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.takes_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        scroll.set_child(self.takes_box)
        tk_card.append(scroll)
        root.append(tk_card)

    def _on_vol_changed(self, scale):
        v = int(round(scale.get_value()))
        self.engine.backing_volume = v / 100.0
        self.vol_val_lbl.set_text(f"{v}%")

    def _load_song_tab(self):
        if not _HAS_TAB_VIEW:
            return
        songs_file = SONGS_DIR / "songs.json"
        if not songs_file.exists():
            return
        try:
            cfg = json.loads(songs_file.read_bytes())
            tabs_cfg = tab_store.get_song_tabs_cfg(cfg, self.song_dir.name)
            rel_file = tabs_cfg.get("file") or ""
            if not rel_file:
                return
            tab_path = SONGS_DIR / rel_file
            if not tab_path.is_file():
                return
            score = gp_parser.parse_tab_file(tab_path)
            if not score.parts:
                return
            slots = gp_parser.build_playback_slots(score)
            slots = gp_parser.compute_slot_timings(
                slots,
                sync_anchors=tabs_cfg.get("sync_anchors") or (),
                offset=float(tabs_cfg.get("offset") or 0.0),
            )
            default_part = tabs_cfg.get("default_part")
            if default_part is not None and 0 <= int(default_part) < len(score.parts):
                p_idx = int(default_part)
            else:
                bass_idx = next(
                    (
                        i for i, p in enumerate(score.parts)
                        if p.is_fretted and ("bass" in p.name.lower() or p.string_count == 4)
                    ),
                    0,
                )
                p_idx = bass_idx
            self._tab_score = score
            self._tab_slots = slots
            self._tab_part_idx = p_idx
        except Exception as e:
            print(f"Warning: could not load tab for {self.song_dir.name}: {e}", file=sys.stderr)
            self._tab_score = None
            self._tab_slots = []

    def _on_tab_part_changed(self, dd, _pspec):
        if self._updating_tab_dd or self._tab_score is None:
            return
        idx = int(dd.get_selected())
        if 0 <= idx < len(self._tab_score.parts) and idx != self._tab_part_idx:
            self._tab_part_idx = idx
            self._tab_loaded_sig = None
            self._refresh_tab_for_scene()

    def _on_tab_toggle_clicked(self, _btn):
        if self.tab_scroll is None or self.tab_toggle_btn is None:
            return
        self._tab_collapsed = not self._tab_collapsed
        self.tab_scroll.set_visible(not self._tab_collapsed)
        self.tab_toggle_btn.set_label("Show" if self._tab_collapsed else "Hide")

    def _tab_loop_range(self, scene: dict) -> tuple[float, float] | None:
        ss = scene.get("song_start_s")
        if ss is None:
            return None
        return (float(ss) + float(scene["entry_s"]), float(ss) + float(scene["duration"]))

    def _reset_tab_idle(self):
        if self.tab_canvas is None or self._tab_score is None:
            return
        scene = self._current_scene()
        ss = scene.get("song_start_s")
        if ss is None:
            return
        entry_song_t = float(ss) + float(scene["entry_s"])
        self.tab_canvas.set_state(entry_song_t, self._tab_loop_range(scene))

    def _refresh_tab_for_scene(self):
        if self.tab_canvas is None or self._tab_score is None or not self._tab_slots:
            self.tab_card.set_visible(False)
            return
        scene = self._current_scene()
        ss = scene.get("song_start_s")
        if ss is None:
            self.tab_card.set_visible(False)
            return
        self.tab_card.set_visible(True)
        part = self._tab_score.parts[self._tab_part_idx]
        sig = (scene["key"], self._tab_part_idx)
        if self._tab_loaded_sig != sig:
            self._tab_loaded_sig = sig
            start_s = float(ss)
            end_s = start_s + float(scene["duration"])
            clipped = slice_slots_for_window(self._tab_slots, start_s, end_s)
            self.tab_canvas.set_data(part, clipped, unroll=True)
            self.tab_canvas.set_auto_follow(True)
            tun = gp_parser.format_tuning_short(part.tuning_labels) if part.is_fretted and part.tuning_labels else ""
            tun_txt = f" ({tun})" if tun else ""
            if clipped:
                bar_txt = f"Bars {clipped[0].bar_number}–{clipped[-1].bar_number}"
            else:
                bar_txt = "No bars in range"
            self.tab_hdr_lbl.set_text(f"Tab — {part.name}{tun_txt} · {bar_txt}")
        if self._anim_mode == "idle":
            self._reset_tab_idle()

    def _save_metronome_json(self):
        metro_path = self.song_dir / "metronome.json"
        cfg = {}
        for s in self.scenes:
            rec = {
                "entry_s": round(float(s["entry_s"]), 3),
                "bpm": round(float(s["bpm"]), 1),
                "default_entry_s": round(float(s.get("default_entry_s", s["entry_s"])), 3),
                "default_bpm": round(float(s.get("default_bpm", s["bpm"])), 1),
                "count_in_beats": int(s.get("count_in_beats", 4)),
            }
            if s.get("song_start_s") is not None:
                rec["song_start_s"] = round(float(s["song_start_s"]), 3)
            cfg[s["key"]] = rec
        tmp = metro_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(cfg, indent=2) + "\n")
        os.replace(tmp, metro_path)

    def _on_reset_entry_default(self, _btn):
        if self.engine.is_running:
            return
        self.player.stop()
        scene = self._current_scene()
        scene["entry_s"] = round(float(scene.get("default_entry_s", scene["entry_s"])), 3)
        scene["bpm"] = round(float(scene.get("default_bpm", scene["bpm"])), 1)
        self.prep_cache.pop(scene["key"], None)
        self._save_metronome_json()
        with self.store.lock:
            self.store.data["scenes"][scene["key"]]["entry_s"] = scene["entry_s"]
            self.store.data["scenes"][scene["key"]]["bpm"] = scene["bpm"]
            self.store._save_unlocked(self.store.data)
        self.loop_lbl.set_text(
            f"Reset to AI default (entry {scene['entry_s']:.2f}s · {scene['bpm']:.1f} BPM)"
        )
        self._refresh_all()

    def _on_waveform_entry_preview(self, orig_entry_s: float):
        self.bpm_pill.set_label(f"entry {orig_entry_s:.2f}s ↺")

    def _on_waveform_entry_commit(self, orig_entry_s: float):
        if self.engine.is_running:
            return
        self.player.stop()
        scene = self._current_scene()
        scene["entry_s"] = round(orig_entry_s, 3)
        self.prep_cache.pop(scene["key"], None)
        self._save_metronome_json()
        with self.store.lock:
            self.store.data["scenes"][scene["key"]]["entry_s"] = scene["entry_s"]
            self.store._save_unlocked(self.store.data)
        self._refresh_all()

    def _on_bpm_changed(self, spin):
        if self._updating_bpm_ui or self.engine.is_running:
            return
        self.player.stop()
        scene = self._current_scene()
        bpm = round(float(spin.get_value()), 1)
        scene["bpm"] = bpm
        self.prep_cache.pop(scene["key"], None)
        self._save_metronome_json()
        with self.store.lock:
            self.store.data["scenes"][scene["key"]]["bpm"] = bpm
            self.store._save_unlocked(self.store.data)
        self._refresh_all()

    def _on_metronome_toggled(self, _chk):
        ci = self.countin_chk.get_active()
        rf = self.riff_click_chk.get_active()
        self.engine.count_in_enabled = ci
        self.engine.riff_click_enabled = rf
        self.waveform.set_markers_visible(ci, rf)

    def _on_scene_selected(self, idx: int):
        if idx < 0 or idx >= len(self.scenes) or idx == self.current_idx:
            return
        if self.engine.is_running:
            return
        self.player.stop()
        self._anim_mode = "idle"
        self.current_idx = idx
        scene = self._current_scene()
        self.loop_lbl.set_text(f"Scene {scene['num']} — {scene['name']}")
        self._refresh_all()

    def _on_anim_tick(self):
        if self._anim_mode == "idle":
            return True
        dt = time.monotonic() - self._anim_anchor_t
        pos = self._anim_anchor_pos + dt
        if self._anim_mode == "rec_loop":
            pos = pos % max(0.01, self._anim_total_s)
            wf_mode = "countin" if pos < self._anim_entry_s else "recording"
            self.waveform.set_playhead(pos / max(0.01, self._anim_total_s), wf_mode)
        elif self._anim_mode == "playing_full":
            pos = min(self._anim_total_s, pos)
            self.waveform.set_playhead(pos / max(0.01, self._anim_total_s), "playing")
            self.time_lbl.set_text(f"{self._fmt_t(pos)} / {self._fmt_t(self._anim_total_s)}")
        elif self._anim_mode == "playing_riff":
            pos = min(self._anim_total_s, pos)
            self.waveform.set_playhead(pos / max(0.01, self._anim_total_s), "playing")
            riff_elapsed = max(0.0, pos - self._anim_entry_s)
            riff_dur = max(0.01, self._anim_total_s - self._anim_entry_s)
            self.time_lbl.set_text(f"take {self._fmt_t(riff_elapsed)} / {self._fmt_t(riff_dur)}")
        if self.tab_canvas is not None and self._tab_score is not None:
            scene = self._current_scene()
            ss = scene.get("song_start_s")
            if ss is not None:
                prep = self._get_prep(scene)
                song_pos = float(ss) + (pos - float(prep["prefix_s"]))
                self.tab_canvas.set_state(song_pos, self._tab_loop_range(scene))
        return True

    def _on_preview_backing(self, _btn):
        if self.engine.is_running:
            return
        scene = self._current_scene()
        item_id = f"backing:{scene['key']}"
        if self.player.playing_id == item_id:
            self.player.stop()
            self._anim_mode = "idle"
            self.waveform.set_playhead(0.0, "idle")
            self._reset_tab_idle()
            self._refresh_takes_list()
            return
        prep = self._get_prep(scene)
        stereo = prep["backing"] * self.engine.backing_volume
        if self.countin_chk.get_active():
            stereo = stereo + prep["countin_overlay"]
        if self.riff_click_chk.get_active():
            stereo = stereo + prep["riff_overlay"]
        stereo = np.clip(stereo, -0.98, 0.98).astype(np.float32)

        self._anim_mode = "playing_full"
        self._anim_anchor_t = time.monotonic()
        self._anim_anchor_pos = 0.0
        self._anim_total_s = prep["total_s"]
        self._anim_entry_s = prep["entry_s"]
        self.player.play_stereo(item_id, stereo)
        self._refresh_takes_list()

    def _on_record_toggle(self, _btn):
        if self.engine.is_running:
            self.rec_btn.set_sensitive(False)
            self.loop_lbl.set_text("Stopping…")
            self.engine.stop()
            return
        self.player.stop()
        scene = self._current_scene()
        prep = self._get_prep(scene)
        for p in self.scene_pills.values():
            p.set_sensitive(False)
        self.backing_play_btn.set_sensitive(False)
        self.bpm_spin.set_sensitive(False)
        self.bpm_pill.set_sensitive(False)
        self.waveform.set_drag_enabled(False)
        self.rec_btn.set_label("■")
        self.rec_btn.add_css_class("rec-btn-live")
        self.loop_lbl.set_text(f"Connecting Scarlett Mic1 for Scene {scene['num']}…")
        self.waveform.set_playhead(0.0, "idle")
        self.engine.start(scene, prep)

    def _on_rec_started(self, scene_key: str, total_s: float, entry_s: float):
        self.loop_lbl.set_text("Loop #1 — Count-in (1 · 2 · 3 · 4)…")
        self.time_lbl.set_text(f"00:00.0 / {self._fmt_t(total_s)}")
        self._anim_mode = "rec_loop"
        self._anim_anchor_t = time.monotonic()
        self._anim_anchor_pos = 0.0
        self._anim_total_s = total_s
        self._anim_entry_s = entry_s
        return False

    def _on_rec_progress(self, loop_num: int, pos_s: float, total_s: float, entry_s: float, pk: float, rms: float):
        if not self.engine.is_running:
            return False
        if pos_s < entry_s:
            self.loop_lbl.set_text(f"Loop #{loop_num} — Count-in… get ready!")
        else:
            self.loop_lbl.set_text(f"Loop #{loop_num} — RECORDING bassline (Stop when satisfied)")
        self.time_lbl.set_text(f"{self._fmt_t(pos_s)} / {self._fmt_t(total_s)}")
        self._anim_anchor_t = time.monotonic()
        self._anim_anchor_pos = pos_s
        self._anim_total_s = total_s
        self._anim_entry_s = entry_s

        norm = min(1.0, max(0.0, (pk + 60.0) / 60.0))
        self.meter_bar.set_fraction(norm)
        self.meter_bar.remove_css_class("meter-hot")
        self.meter_bar.remove_css_class("meter-clip")
        if pk >= -1.0:
            self.meter_bar.add_css_class("meter-clip")
        elif pk >= -9.0:
            self.meter_bar.add_css_class("meter-hot")
        return False

    def _on_take_saved(self, scene_key: str, rec: dict):
        self._refresh_all()
        return False

    def _on_rec_stopped(
        self,
        scene_key: str,
        completed_n: int,
        last_completed_id: str | None,
        error_msg: str | None,
    ):
        self.rec_btn.set_sensitive(True)
        self.rec_btn.set_label("●")
        self.rec_btn.remove_css_class("rec-btn-live")
        for p in self.scene_pills.values():
            p.set_sensitive(True)
        self.backing_play_btn.set_sensitive(True)
        self.bpm_spin.set_sensitive(True)
        self.bpm_pill.set_sensitive(True)
        self.waveform.set_drag_enabled(True)
        self._anim_mode = "idle"
        self.waveform.set_playhead(0.0, "idle")
        self._reset_tab_idle()
        self.meter_bar.set_fraction(0.0)
        self.meter_bar.remove_css_class("meter-hot")
        self.meter_bar.remove_css_class("meter-clip")

        if error_msg:
            self.loop_lbl.set_text(f"Error: {error_msg}")
        elif last_completed_id:
            self.loop_lbl.set_text(f"Done — {last_completed_id} selected for FX")
        else:
            self.loop_lbl.set_text("Stopped — no full loop completed")
        self._refresh_all()
        return False

    def _on_play_take(self, take: dict):
        if self.engine.is_running:
            return
        scene = self._current_scene()
        prep = self._get_prep(scene)
        item_id = f"take:{scene['key']}:{take['id']}"
        if self.player.playing_id == item_id:
            self.player.stop()
            self._anim_mode = "idle"
            self.waveform.set_playhead(0.0, "idle")
            self._reset_tab_idle()
            self._refresh_takes_list()
            return
        try:
            mono = np.fromfile(take["f32"], dtype=np.float32)
            # Gentle headphone monitoring lift without altering saved bit-exact DI files
            boosted = np.tanh(mono * 2.8) * 0.90
            stereo = np.stack([boosted, boosted], axis=1).astype(np.float32)

            # Align backing track to the exact entry_frame if take was recorded post-entry
            has_offset = "backing_offset_s" in take
            start_frame = prep["entry_frame"] if has_offset else 0
            if self.mix_chk.get_active():
                back_seg = prep["backing"][start_frame:]
                n = min(len(stereo), len(back_seg))
                stereo[:n] = np.clip(
                    stereo[:n] * 0.85 + back_seg[:n] * (self.engine.backing_volume * 0.55),
                    -0.98,
                    0.98,
                )

            self._anim_mode = "playing_riff" if has_offset else "playing_full"
            self._anim_anchor_t = time.monotonic()
            self._anim_anchor_pos = prep["entry_s"] if has_offset else 0.0
            self._anim_total_s = prep["total_s"]
            self._anim_entry_s = prep["entry_s"]
            self.player.play_stereo(item_id, stereo)
        except Exception as e:
            self.loop_lbl.set_text(f"Playback error: {e}")
        self._refresh_takes_list()

    def _on_preview_done(self, _item_id: str):
        if not self.engine.is_running and self.player.playing_id is None:
            self._anim_mode = "idle"
            self.waveform.set_playhead(0.0, "idle")
            self._reset_tab_idle()
            prep = self._get_prep(self._current_scene())
            self.time_lbl.set_text(f"00:00.0 / {self._fmt_t(prep['total_s'])}")
        self._refresh_takes_list()
        return False

    def _on_set_main(self, take_id: str):
        scene = self._current_scene()
        self.store.set_main(scene["key"], take_id)
        self._refresh_all()

    def _on_delete_take(self, take_id: str):
        if self.engine.is_running:
            return
        scene = self._current_scene()
        if self.player.playing_id == f"take:{scene['key']}:{take_id}":
            self.player.stop()
        self.store.delete_take(scene["key"], take_id)
        self._refresh_all()

    def _refresh_all(self):
        cur_scene = self._current_scene()
        prep = self._get_prep(cur_scene)
        for s in self.scenes:
            entry = self.store.get_scene_entry(s["key"])
            pill = self.scene_pills[s["key"]]
            has_main = bool(entry.get("main_take"))
            pill.set_label(f"S{s['num']} ✓" if has_main else f"S{s['num']}")
            pill.remove_css_class("pill-ready")
            pill.remove_css_class("pill-active")
            if has_main:
                pill.add_css_class("pill-ready")
            if s["key"] == cur_scene["key"]:
                pill.add_css_class("pill-active")

        self._updating_bpm_ui = True
        self.bpm_spin.set_value(prep["bpm"])
        self._updating_bpm_ui = False
        self.bpm_pill.set_label(f"entry {prep['orig_entry_s']:.2f}s ↺")
        self.bpm_pill.set_tooltip_text(
            f"Click to reset to AI default (entry {cur_scene['default_entry_s']:.2f}s · {cur_scene['default_bpm']:.1f} BPM)"
        )
        if not self.engine.is_running:
            self.time_lbl.set_text(f"00:00.0 / {self._fmt_t(prep['total_s'])}")
            self.waveform.set_prepared_audio(prep)
            self.waveform.set_markers_visible(
                self.countin_chk.get_active(),
                self.riff_click_chk.get_active(),
            )
            if self.player.playing_id is None:
                self._anim_mode = "idle"
                self.waveform.set_playhead(0.0, "idle")
            self._refresh_tab_for_scene()
        self._refresh_takes_list()

    def _refresh_takes_list(self):
        scene = self._current_scene()
        entry = self.store.get_scene_entry(scene["key"])
        takes = entry.get("takes", [])
        main_id = entry.get("main_take")

        backing_id = f"backing:{scene['key']}"
        if self.player.playing_id == backing_id:
            self.backing_play_btn.set_label("■")
            self.backing_play_btn.add_css_class("play-btn-active")
        else:
            self.backing_play_btn.set_label("▶")
            self.backing_play_btn.remove_css_class("play-btn-active")

        self.takes_hdr_lbl.set_text(f"Looped Recordings — Scene {scene['num']} ({len(takes)})")

        child = self.takes_box.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            self.takes_box.remove(child)
            child = nxt

        if not takes:
            empty = Gtk.Label(
                label="No recordings yet for this scene.\nClick ● to start recording.",
                xalign=0,
                wrap=True,
            )
            empty.add_css_class("sub-lbl")
            empty.set_margin_top(10)
            empty.set_margin_start(4)
            self.takes_box.append(empty)
            return

        for take in reversed(takes):
            is_main = take["id"] == main_id
            row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            row.add_css_class("take-row")
            if is_main:
                row.add_css_class("take-row-main")

            play_id = f"take:{scene['key']}:{take['id']}"
            is_playing = self.player.playing_id == play_id
            play_btn = Gtk.Button(label="■" if is_playing else "▶")
            play_btn.add_css_class("small-btn")
            play_btn.set_tooltip_text("Stop" if is_playing else "Play")
            if is_playing:
                play_btn.add_css_class("play-btn-active")
            play_btn.set_sensitive(not self.engine.is_running)
            play_btn.connect("clicked", lambda _b, t=take: self._on_play_take(t))
            row.append(play_btn)

            info = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            info.set_hexpand(True)
            top = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            name_lbl = Gtk.Label(label=f"Take #{take['num']}", xalign=0)
            top.append(name_lbl)
            if is_main:
                b = Gtk.Label(label="★ SELECTED FOR FX")
                b.add_css_class("main-badge")
                top.append(b)
            info.append(top)

            clip_txt = f" · {take['clips']} clips!" if take.get("clips", 0) > 0 else " · 0 clips"
            sub = Gtk.Label(
                label=f"{take['duration']:.1f}s · peak {take['peak_dbfs']:.1f} dBFS · {take.get('created_at', '')}{clip_txt}",
                xalign=0,
            )
            sub.add_css_class("sub-lbl")
            info.append(sub)
            row.append(info)

            if not is_main:
                mk_btn = Gtk.Button(label="Use")
                mk_btn.add_css_class("small-btn")
                mk_btn.set_tooltip_text("Use this take for FX")
                mk_btn.set_sensitive(not self.engine.is_running)
                mk_btn.connect("clicked", lambda _b, tid=take["id"]: self._on_set_main(tid))
                row.append(mk_btn)

            del_btn = Gtk.Button(label="✕")
            del_btn.add_css_class("danger-btn")
            del_btn.set_tooltip_text(f"Delete {take['id']}")
            del_btn.set_sensitive(not self.engine.is_running)
            del_btn.connect("clicked", lambda _b, tid=take["id"]: self._on_delete_take(tid))
            row.append(del_btn)

            self.takes_box.append(row)

    @staticmethod
    def _fmt_t(sec: float) -> str:
        m = int(sec // 60)
        s = sec % 60.0
        return f"{m:02d}:{s:04.1f}"

    def _on_close(self, _win):
        self.engine.stop()
        self.player.stop()
        return False


class LoopRecorderApp(Gtk.Application):
    def __init__(self, song_dir: Path):
        super().__init__(application_id="local.bias.LoopRecorder")
        self.song_dir = song_dir
        self.win = None

    def do_activate(self):
        if not self.win:
            self.win = LoopRecorderWindow(self, self.song_dir)
        self.win.present()


def main():
    ap = argparse.ArgumentParser(description="BIAS FX 2 Loop Recorder UI")
    ap.add_argument(
        "song_dir",
        nargs="?",
        default=str(DEFAULT_SONG_DIR),
        help="Folder containing 01_*.wav .. 04_*.wav play-along clips",
    )
    args = ap.parse_args()
    song_dir = Path(args.song_dir).expanduser().resolve()
    if not song_dir.is_dir():
        print(f"Error: folder not found: {song_dir}", file=sys.stderr)
        sys.exit(1)

    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app = LoopRecorderApp(song_dir)
    sys.exit(app.run([]))


if __name__ == "__main__":
    main()
