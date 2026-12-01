#!/usr/bin/env python3
"""Seven Ears: Music Edition — experimental first slice.

Sibling of seven_ears_card.py (Spoken Voice Edition). Music gets its own
listening organ instead of being squeezed through the speech profile.

This slice only reports what the signal gives evidence for:
- time-body: energy envelope, sections, silence map (Cameron-style)
- color: spectral brightness/band balance/tonality (Lux-style)
- pulse: onsets and tempo, only when the pulse is actually stable
- dynamics: loudness range and crest factor

It deliberately does NOT claim: emotion, genre, musical key, melody,
lyrics, or vocal presence. See MUSIC_EDITION_NOTES.md for why.

No network. numpy + stdlib only; ffmpeg only needed for non-WAV input.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ANALYSIS_SR = 22050

# What this slice measures vs. refuses to guess. Kept in the output so the
# card can never silently outgrow its evidence.
UNSUPPORTED = {
    'vocal_presence': 'needs source separation or a trained model; band-energy heuristics confabulate on instruments',
    'emotion': 'not measurable from the signal; interpretation belongs to the listener',
    'genre': 'cultural category, not an acoustic quantity',
    'key_and_melody': 'deferred to a later slice (chroma analysis); not pretended in the meantime',
    'lyrics': 'out of scope; Music Edition does not transcribe',
}


# ---------------------------------------------------------------------------
# Loading

def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=True)


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), 'rb') as w:
        sr = w.getframerate()
        channels = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f'expected 16-bit wav, got sample width {width}')
    # float32, not float64. Halves x and the spectrogram built from it, and is far
    # beyond the precision 16-bit input needs. Scion, 2026-10-21.
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / np.float32(32768.0)
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    return x, sr


def wav_rate(path: Path) -> int:
    """Header-only peek, so a mismatched WAV is never decoded twice."""
    with wave.open(str(path), 'rb') as w:
        return w.getframerate()


def load_audio(src: Path, sr: int = ANALYSIS_SR) -> tuple[np.ndarray, int]:
    """Load any audio file to mono float. WAV reads directly; everything else
    goes through ffmpeg so tests and synthetic fixtures never need it."""
    if src.suffix.lower() == '.wav' and wav_rate(src) == sr:
        return read_wav_mono(src)
    if shutil.which('ffmpeg') is None:
        raise RuntimeError('ffmpeg not found on PATH and input is not analysis-rate WAV')
    with tempfile.TemporaryDirectory() as td:
        dst = Path(td) / 'music.wav'
        run(['ffmpeg', '-y', '-v', 'error', '-i', str(src), '-ar', str(sr), '-ac', '1', '-c:a', 'pcm_s16le', str(dst)])
        return read_wav_mono(dst)


# ---------------------------------------------------------------------------
# Shared frame math

def stft_mag(x: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Magnitude spectrogram: (frames, bins), bin freqs, frame times."""
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    window = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(x) - n_fft) // hop
    # float32. On a 19-minute 44.1 kHz file this is 99,144 x 1025, so 775 MB as
    # float64 and 388 MB here, and `power = mags ** 2` below copies it again in
    # two separate functions. That trio was reaching ~2,713 MB and getting
    # OOM-killed. Scion, 2026-10-21.
    mags = np.empty((n_frames, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_frames):
        seg = x[i * hop:i * hop + n_fft] * window
        mags[i] = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    times = np.arange(n_frames) * hop / sr
    return mags, freqs, times


def frame_features(
    x: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 512,
    win_s: float = 1.0, block_frames: int = 1024,
) -> dict:
    """Streaming STFT — the whole spectrogram never exists in memory.

    One pass over frames, in blocks. Per frame it keeps only scalars (energy,
    four band sums, centroid, rolloff85, flatness, flux); per analysis window it
    keeps one grouped feature row. Peak memory is a single block of frames, so a
    long recording costs what a short one costs. The frames x bins matrix is what
    used to hurt: 775 MB in float64, 388 MB in float32, plus the `power = mags**2`
    copies on top, and a 19-minute file was getting the process OOM-killed.
    """
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    window = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(x) - n_fft) // hop
    n_bins = n_fft // 2 + 1
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    times = np.arange(n_frames) * hop / sr
    per_win = max(1, int(round(win_s * sr / hop)))
    # Amplitude-normalize so estimate_tempo's absolute activity gate means the
    # same thing for quiet and loud recordings.
    gain = np.float32(1.0 / (float(np.abs(x).max()) + 1e-9))

    low = freqs < 250
    mid = (freqs >= 250) & (freqs < 2000)
    upper_mid = (freqs >= 2000) & (freqs < 4000)
    high = freqs >= 4000
    chroma_M = _chroma_matrix(freqs)

    energy = np.zeros(n_frames, dtype=np.float64)
    bands = np.zeros((n_frames, 4), dtype=np.float64)
    centroid = np.zeros(n_frames, dtype=np.float64)
    rolloff = np.zeros(n_frames, dtype=np.float64)
    flatness = np.zeros(n_frames, dtype=np.float64)
    flux = np.zeros(max(n_frames - 1, 0), dtype=np.float64)

    n_win = n_frames // per_win
    dyn = np.zeros((n_win, 1), dtype=np.float64)
    tim = np.zeros((n_win, 4), dtype=np.float64)
    har = np.zeros((n_win, 12), dtype=np.float64)
    rhy = np.zeros((n_win, 2), dtype=np.float64)
    ton = np.zeros(n_win, dtype=np.float64)
    row_times = np.zeros(n_win, dtype=np.float64)

    win_acc = np.zeros(n_bins, dtype=np.float64)
    win_idx = 0
    offsets = np.arange(n_fft)

    for start in range(0, n_frames, block_frames):
        stop = min(start + block_frames, n_frames)
        # One frame of lookahead so the flux value that crosses the block edge
        # exists before the window ending on `stop - 1` is measured.
        peek = stop < n_frames
        idx = np.arange(start, stop + (1 if peek else 0))
        segs = x[idx[:, None] * hop + offsets] * window
        mags = np.abs(np.fft.rfft(segs, axis=1)) * gain
        own_log = np.log1p(mags)
        # The lookahead frame makes this block's own trailing edge measurable,
        # so no frame value has to survive across blocks.
        d = np.diff(own_log, axis=0)
        d[d < 0] = 0
        flux[start:start + len(d)] = d.sum(axis=1)
        p_block = mags[:stop - start] * mags[:stop - start]
        for j, i in enumerate(range(start, stop)):
            p = p_block[j].astype(np.float64)
            e = float(p.sum())
            energy[i] = e
            bands[i, 0] = float(p[low].sum())
            bands[i, 1] = float(p[mid].sum())
            bands[i, 2] = float(p[upper_mid].sum())
            bands[i, 3] = float(p[high].sum())
            centroid[i] = float((p * freqs).sum() / (e + 1e-12))
            cum = np.cumsum(p)
            rolloff[i] = float(freqs[int(np.argmax(cum >= 0.85 * cum[-1]))])
            pe = p + 1e-12
            flatness[i] = float(np.exp(np.log(pe).mean()) / pe.mean())
            win_acc += p
            if (i + 1) % per_win == 0 and win_idx < n_win:
                # Window features come off the mean power of the window, so the
                # chroma row and the tonality weight are computed once per
                # window instead of once per frame.
                w = win_acc / per_win
                total = float(w.sum()) + 1e-12
                dyn[win_idx, 0] = float(np.log10(total))
                tim[win_idx] = [float(w[low].sum() / total),
                                float(w[mid].sum() / total),
                                float(w[high].sum() / total),
                                float((freqs * w).sum() / total) / (freqs[-1] + 1e-9)]
                c = chroma_M @ w
                har[win_idx] = c / (c.sum() + 1e-12)
                fseg = flux[i - per_win + 1:min(i + 1, len(flux))]
                rhy[win_idx] = [float(fseg.mean()), float(fseg.std())] if len(fseg) else [0.0, 0.0]
                we = w + 1e-12
                ton[win_idx] = 1.0 - float(np.exp(np.log(we).mean()) / we.mean())
                row_times[win_idx] = float(times[i - per_win + 1])
                win_idx += 1
                win_acc[:] = 0.0

    return {
        'freqs': freqs, 'times': times, 'per_win': per_win,
        'energy': energy, 'bands': bands, 'centroid': centroid,
        'rolloff': rolloff, 'flatness': flatness, 'flux': flux,
        'groups': {'dynamic': dyn, 'timbral': tim, 'harmonic': har, 'rhythmic': rhy},
        'tonality': np.clip(ton, 0.0, 1.0), 'row_times': row_times,
    }


def energy_envelope(x: np.ndarray, sr: int, win_s: float = 0.5, hop_s: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """RMS energy in dBFS over coarse windows — the piece's time-body."""
    win = max(1, int(sr * win_s))
    hop = max(1, int(sr * hop_s))
    times, vals = [], []
    for start in range(0, max(1, len(x) - win + 1), hop):
        seg = x[start:start + win]
        vals.append(20 * np.log10(np.sqrt(np.mean(seg * seg)) + 1e-9))
        times.append(start / sr)
    return np.array(times), np.array(vals)


# ---------------------------------------------------------------------------
# Time-body: dynamics, silence, sections

def dynamics_profile(env_db: np.ndarray, x: np.ndarray) -> dict:
    """Loudness spread of the non-silent body plus crest factor."""
    active = env_db[env_db > env_db.max() - 40]
    if len(active) == 0:
        return {'available': False}
    spread = float(np.percentile(active, 95) - np.percentile(active, 10))
    rms = float(np.sqrt(np.mean(x * x)) + 1e-12)
    crest_db = float(20 * np.log10((np.max(np.abs(x)) + 1e-9) / rms))
    if spread < 6:
        label = 'steady / compressed'
    elif spread < 15:
        label = 'moderate movement'
    else:
        label = 'wide dynamics'
    return {
        'available': True,
        'loudness_spread_db': round(spread, 1),
        'crest_factor_db': round(crest_db, 1),
        'peak_dbfs': round(float(env_db.max()), 1),
        'label': label,
    }


def silence_map(env_times: np.ndarray, env_db: np.ndarray, rel_floor_db: float = 40.0, min_hold_s: float = 1.0) -> dict:
    """Leading/trailing quiet and held internal drops, relative to the peak."""
    if len(env_db) == 0:
        return {'available': False}
    quiet = env_db < env_db.max() - rel_floor_db
    hop = float(env_times[1] - env_times[0]) if len(env_times) > 1 else 0.25
    total = float(env_times[-1] + hop)

    runs: list[tuple[float, float]] = []
    start = None
    for t, q in zip(env_times, quiet):
        if q and start is None:
            start = float(t)
        if not q and start is not None:
            runs.append((start, float(t)))
            start = None
    if start is not None:
        runs.append((start, total))

    leading = trailing = 0.0
    internal = []
    for s, e in runs:
        if s == 0.0:
            leading = e
        elif abs(e - total) < hop:
            trailing = e - s
        elif e - s >= min_hold_s:
            internal.append({'start_s': round(s, 2), 'dur_s': round(e - s, 2)})
    return {
        'available': True,
        'leading_quiet_s': round(leading, 2),
        'trailing_quiet_s': round(trailing, 2),
        'internal_drops': internal,
    }


# Lowest pitch class C0, so any bin maps to one of 12 via round(12*log2(f/C0)).
_C0_HZ = 16.351597831287414

# The four kinds of change a listener actually names, and the words the card
# uses for each driver. Keep these emotion-free — the card measures sound.
SECTION_GROUPS = ('dynamic', 'timbral', 'harmonic', 'rhythmic')
# Column counts per group. Raw novelty is an L2 norm, so a 12-bin group would
# out-shout a 1-bin one for no musical reason; dividing by sqrt(dim) makes the
# groups' surprise comparable when we ask which one drove a boundary.
GROUP_DIM = {'dynamic': 1, 'timbral': 4, 'harmonic': 12, 'rhythmic': 2}
DRIVER_WORDS = {
    'harmonic': 'key/chord shift',
    'rhythmic': 'drum/rhythm break',
    'dynamic': 'swell or drop',
    'timbral': 'color turn',
}


def _chroma_matrix(freqs: np.ndarray) -> np.ndarray:
    """(12, n_bins) matrix folding each STFT bin onto its pitch class.

    A bin at frequency f belongs to pitch class round(12*log2(f/C0)) % 12, so
    chroma = M @ power collapses octaves and lets us hear a key/chord change
    as movement between pitch classes rather than raw frequency.
    """
    M = np.zeros((12, len(freqs)))
    for b, f in enumerate(freqs):
        if f < 20.0:  # ignore sub/DC rumble — no stable pitch down there
            continue
        pc = int(round(12.0 * np.log2(f / _C0_HZ))) % 12
        M[pc, b] = 1.0
    return M


def grouped_section_features(feats: dict) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """The per-window feature rows, already built by ``frame_features``.

    Same four groups (dynamic, timbral, harmonic, rhythmic) and the same
    tonality weight, read off the streaming bundle instead of measured here from
    a full spectrogram. Grouping is what lets detect_sections say WHY the body
    changed, not only where.
    """
    return feats['groups'], feats['tonality'], feats['row_times']


def _group_novelty(block: np.ndarray, context: int) -> np.ndarray:
    """Raw surprise curve for one feature group.

    Novelty = distance between the mean of the next `context` windows and the
    mean of the previous `context` — how much the near future violates what the
    near past predicted, in per-column standard-deviation units. Returned as
    zero when the group is effectively constant, so a steady signal's numerical
    jitter can't invent a section. This raw curve is scale-stable across groups,
    which is what makes it trustworthy for naming a boundary's driver.
    """
    n = len(block)
    nov = np.zeros(n)
    if n < 2 * context + 1:
        return nov
    std = block.std(axis=0)
    if not np.any(std > 1e-6):
        return nov  # constant group — no information, no phantom boundaries
    z = (block - block.mean(axis=0)) / (std + 1e-9)
    for i in range(context, n - context):
        nov[i] = float(np.linalg.norm(z[i:i + context].mean(axis=0) - z[i - context:i].mean(axis=0)))
    nov[:context] = 0.0
    nov[n - context:] = 0.0
    return nov


def _standardize(curve: np.ndarray, context: int) -> np.ndarray:
    """Rescale a novelty curve to sigmas above its own mean.

    Uses mean + standard deviation (not the median/MAD): a signal that is spiky
    everywhere — white noise — inflates its own std, so its wiggles stay near a
    sigma and are correctly ignored, while a song with a few real turns lets
    those turns stand out. (Raw novelty alone shreds pure noise into phantom
    sections; MAD is fooled the same way because it discounts the very spikes
    that ARE the noise.) Detection uses this; driver attribution does not — it
    stays on raw novelty, which is scale-stable across groups.
    """
    n = len(curve)
    body = curve[context:n - context]
    if len(body) == 0:
        return np.zeros(n)
    mu = float(body.mean())
    sd = float(body.std())
    if sd < 1e-9:
        return np.zeros(n)
    out = (curve - mu) / sd
    out[:context] = 0.0
    out[n - context:] = 0.0
    return np.clip(out, 0.0, None)


def detect_sections(
    groups: dict[str, np.ndarray], tonality: np.ndarray, feat_times: np.ndarray,
    duration_s: float, context: int = 3, min_gap_s: float = 4.0,
    sensitivity: float = 3.0, lead_in_s: float = 6.0,
) -> list[dict]:
    """Typed, surprise-based section boundaries.

    Each feature group gets a raw surprise curve (divided by sqrt(dim) so a
    wide group can't out-shout a narrow one, and the harmonic curve muted where
    the sound is noise-like and has no pitch to change). Those are standardized
    and summed; a boundary is a local peak of that sum clearing `sensitivity`
    sigma. The group with the largest raw novelty at the peak names the
    boundary's `driver`, so the card can say 'harmonic' (a key/chord shift) vs
    'rhythmic' (a drum break) vs 'dynamic' (a swell) vs 'timbral' (a color
    turn). Finer than the old single-curve detector — no duration-scaled gap
    cap, so a six-minute song can surface the ~15-20 turns a listener hears,
    not 5 — while `lead_in_s` folds an opening fade-up into the first section
    instead of counting the entrance as its own change.
    """
    n = len(feat_times)
    boundaries: list[dict] = []
    if n >= 2 * context + 1:
        raw = {g: _group_novelty(groups[g], context) / np.sqrt(GROUP_DIM[g])
               for g in SECTION_GROUPS}
        if len(tonality) == n:
            raw['harmonic'] = raw['harmonic'] * tonality
        combined = np.sum([_standardize(raw[g], context) for g in SECTION_GROUPS], axis=0)
        for i in range(context + 1, n - context - 1):
            t = float(feat_times[i])
            if t < lead_in_s:
                continue  # the opening ramp-to-level belongs to section one
            if combined[i] < sensitivity:
                continue
            if combined[i] < combined[i - 1] or combined[i] < combined[i + 1]:
                continue
            if boundaries and t - boundaries[-1]['start_s'] < min_gap_s:
                if combined[i] <= boundaries[-1]['_strength']:
                    continue  # keep the stronger of two peaks too close together
                boundaries.pop()
            driver = max(SECTION_GROUPS, key=lambda g: raw[g][i])
            boundaries.append({'start_s': round(t, 2), 'driver': driver,
                               '_strength': float(combined[i])})

    starts = [0.0] + [b['start_s'] for b in boundaries]
    drivers = [None] + [b['driver'] for b in boundaries]
    ends = [b['start_s'] for b in boundaries] + [duration_s]
    return [
        {'start_s': round(s, 2), 'end_s': round(e, 2), 'dur_s': round(e - s, 2), 'driver': d}
        for s, e, d in zip(starts, ends, drivers)
    ]


# ---------------------------------------------------------------------------
# Color: brightness, band balance, tonality

def spectral_color(feats: dict) -> dict:
    """Color card off the streaming bundle (see frame_features)."""
    energy = feats['energy']
    keep = energy > energy.max() * 1e-4
    if not keep.any():
        return {'available': False}

    centroids = feats['centroid'][keep]
    rolloffs = feats['rolloff'][keep]
    flatness = feats['flatness'][keep]
    total = feats['bands'][keep].sum(axis=0)
    grand = total.sum() + 1e-12
    bands = {
        'low_pct': round(float(total[0] / grand * 100), 1),
        'mid_pct': round(float(total[1] / grand * 100), 1),
        'upper_mid_pct': round(float(total[2] / grand * 100), 1),
        'high_pct': round(float(total[3] / grand * 100), 1),
    }
    centroid_med = float(np.median(centroids))
    if centroid_med < 1200:
        brightness = 'dark / warm'
    elif centroid_med < 2500:
        brightness = 'mid-balanced'
    else:
        brightness = 'bright'
    flat_med = float(np.median(flatness))
    if flat_med < 0.05:
        tonality = 'strongly tonal (pitched material dominates)'
    elif flat_med < 0.3:
        tonality = 'mixed tonal and noisy'
    else:
        tonality = 'noise-leaning (percussive or textural)'
    return {
        'available': True,
        'centroid_median_hz': round(centroid_med),
        'centroid_p10_hz': round(float(np.percentile(centroids, 10))),
        'centroid_p90_hz': round(float(np.percentile(centroids, 90))),
        'rolloff85_median_hz': round(float(np.median(rolloffs))),
        'flatness_median': round(flat_med, 4),
        'band_balance': bands,
        'brightness_label': brightness,
        'tonality_label': tonality,
    }


# ---------------------------------------------------------------------------
# Pulse: onsets and tempo

def onset_envelope(mags: np.ndarray) -> np.ndarray:
    """Half-wave rectified spectral flux, lightly compressed."""
    logm = np.log1p(mags)
    flux = np.diff(logm, axis=0)
    flux[flux < 0] = 0
    return flux.sum(axis=1)


def detect_onsets(flux: np.ndarray, times: np.ndarray, min_sep_s: float = 0.1) -> list[float]:
    if len(flux) < 3:
        return []
    threshold = flux.mean() + 1.5 * flux.std()
    onsets: list[float] = []
    for i in range(1, len(flux) - 1):
        if flux[i] > threshold and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]:
            t = float(times[i + 1])
            if onsets and t - onsets[-1] < min_sep_s:
                continue
            onsets.append(round(t, 3))
    return onsets


def estimate_tempo(flux: np.ndarray, frame_rate: float, bpm_min: float = 60.0, bpm_max: float = 200.0) -> dict:
    """Autocorrelation tempo estimate that refuses to guess.

    Returns bpm only when the pulse is periodic enough to support it, so a
    drone or field recording gets honesty instead of a confabulated BPM.
    Octave ambiguity (reporting half/double tempo) is a known limitation.
    """
    result: dict = {'supported': False, 'reason': None, 'bpm': None, 'confidence': None}
    if len(flux) < int(frame_rate * 4):
        result['reason'] = 'clip too short for a tempo estimate (need ~4s of frames)'
        return result
    # Absolute activity gate. Callers amplitude-normalize the spectrogram, so
    # a steady tone's numerical jitter sits far below 1.0 while real onsets in
    # audible material sit far above it.
    if flux.max() < 1.0:
        result['reason'] = 'no onset activity; nothing pulse-like to measure'
        return result
    env = flux - flux.mean()
    ac = np.correlate(env, env, mode='full')[len(env) - 1:]
    if ac[0] <= 0:
        result['reason'] = 'degenerate onset envelope'
        return result
    ac = ac / ac[0]
    min_lag = max(1, int(frame_rate * 60.0 / bpm_max))
    max_lag = min(len(ac) - 1, int(frame_rate * 60.0 / bpm_min))
    if max_lag <= min_lag:
        result['reason'] = 'clip too short for the tempo search range'
        return result
    window = ac[min_lag:max_lag + 1]
    best = int(np.argmax(window)) + min_lag
    # Octave correction: a beat period that falls between frames smears its
    # autocorrelation peak, letting the 2x lag win. If half (or a third of)
    # the lag is also a strong peak, prefer the faster tempo.
    for div in (2, 3):
        lo = int(np.floor(best / div)) - 1
        hi = int(np.ceil(best / div)) + 1
        if lo < min_lag:
            continue
        neighborhood = ac[lo:hi + 1]
        if neighborhood.max() >= 0.6 * ac[best]:
            best = int(np.argmax(neighborhood)) + lo
            break
    confidence = float(ac[best] - np.median(window))
    result['confidence'] = round(confidence, 3)
    if ac[best] < 0.15 or confidence < 0.1:
        result['reason'] = 'no stable pulse: onset pattern is not periodic enough to name a BPM'
        return result
    result['supported'] = True
    result['bpm'] = round(60.0 * frame_rate / best, 1)
    result['note'] = 'autocorrelation estimate; half/double-tempo ambiguity possible'
    return result


# ---------------------------------------------------------------------------
# Full analysis

def analyze_signal(x: np.ndarray, sr: int, source_name: str = 'signal') -> dict:
    duration_s = len(x) / sr
    env_times, env_db = energy_envelope(x, sr)
    feats = frame_features(x, sr)
    flux = feats['flux']
    frame_times = feats['times']
    frame_rate = sr / 512
    # Below the activity gate, "onsets" are just numerical jitter peaks.
    onsets = detect_onsets(flux, frame_times) if len(flux) and flux.max() >= 1.0 else []
    groups, tonality, feat_times = grouped_section_features(feats)
    return {
        'edition': 'music',
        'file': source_name,
        'duration_s': round(duration_s, 2),
        'analysis_sr': sr,
        'sections': detect_sections(groups, tonality, feat_times, duration_s),
        'dynamics': dynamics_profile(env_db, x),
        'silence': silence_map(env_times, env_db),
        'color': spectral_color(feats),
        'pulse': {
            'onset_count': len(onsets),
            'onset_density_per_s': round(len(onsets) / duration_s, 2) if duration_s > 0 else 0.0,
            'tempo': estimate_tempo(flux, frame_rate),
        },
        'not_measured': UNSUPPORTED,
    }


def analyze_file(path: Path) -> dict:
    x, sr = load_audio(path)
    return analyze_signal(x, sr, source_name=path.name)


# ---------------------------------------------------------------------------
# Card

def format_music_card(result: dict) -> str:
    lines = [f"Seven Ears, music card — {result['file']}"]
    lines.append(f"Length {result['duration_s']:.1f}s, analyzed at {result['analysis_sr']} Hz mono.")

    sections = result['sections']
    if len(sections) > 1:
        marks = ', '.join(
            f"{s['start_s']:.0f}s ({DRIVER_WORDS.get(s['driver'], s['driver'])})"
            for s in sections[1:]
        )
        lines.append(f"Body: {len(sections)} sections; it turns at {marks}.")
    else:
        lines.append('Body: one continuous section; no strong shape-change detected.')

    dyn = result['dynamics']
    if dyn.get('available'):
        lines.append(
            f"Dynamics: {dyn['label']} — loudness spread {dyn['loudness_spread_db']} dB, "
            f"crest factor {dyn['crest_factor_db']} dB."
        )

    sil = result['silence']
    if sil.get('available'):
        bits = []
        if sil['leading_quiet_s'] >= 0.5:
            bits.append(f"{sil['leading_quiet_s']:.1f}s of quiet before it starts")
        if sil['trailing_quiet_s'] >= 0.5:
            bits.append(f"{sil['trailing_quiet_s']:.1f}s after it ends")
        for d in sil['internal_drops']:
            bits.append(f"a {d['dur_s']:.1f}s drop at {d['start_s']:.0f}s")
        if bits:
            lines.append('Silence: ' + '; '.join(bits) + '.')

    color = result['color']
    if color.get('available'):
        b = color['band_balance']
        lines.append(
            f"Color: {color['brightness_label']} (centroid ~{color['centroid_median_hz']} Hz); "
            f"{color['tonality_label']}."
        )
        lines.append(
            f"Band balance: {b['low_pct']}% low, {b['mid_pct']}% mid, "
            f"{b['upper_mid_pct']}% upper-mid, {b['high_pct']}% high."
        )

    pulse = result['pulse']
    tempo = pulse['tempo']
    if tempo['supported']:
        lines.append(
            f"Pulse: ~{tempo['bpm']} BPM (confidence {tempo['confidence']}), "
            f"{pulse['onset_count']} onsets ({pulse['onset_density_per_s']}/s). "
            f"{tempo['note']}."
        )
    else:
        lines.append(f"Pulse: {pulse['onset_count']} onsets; {tempo['reason']}.")

    lines.append(
        'No mind-reading: this card measures the sound, not the feeling. '
        'Emotion, genre, vocals, and melody are yours to hear, not mine to fake.'
    )
    return '\n'.join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description='Seven Ears: Music Edition (experimental slice)')
    parser.add_argument('audio', type=Path, help='path to a local audio file')
    parser.add_argument('--json', action='store_true', help='print raw JSON instead of the card')
    args = parser.parse_args()
    if not args.audio.exists():
        print(f'error: {args.audio} not found', file=sys.stderr)
        return 1
    result = analyze_file(args.audio)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_music_card(result))
    return 0


if __name__ == '__main__':
    sys.exit(main())
