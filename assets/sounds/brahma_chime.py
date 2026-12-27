# SPDX-License-Identifier: AGPL-3.0-only
"""Brahma startup sound generator ("Brahma Awakens", v3: three-note heartbeat hum).

Deterministic: the same code always renders the same audio.

Tuning: everything is built on 136.1 Hz (the "Om" / Earth-year tone, C#3).

Structure (full version, ~6.2 s):
  0.00  lub: heart thump + hummed C#2 (68.05 Hz)
  0.28  dub: heart thump + hummed G#2 (102 Hz)
  0.95  the big beat: heart thump + a long hum on C#3 (136.1 Hz) with sub
        octaves at 68 and 34 Hz under it
  1.15  glass chimes cascade out of the hum, accelerating and spreading across
        the stereo field (nodes joining the mesh)
  1.95  three-note glass chord over the humming bass; both ring out

Hum: harmonic source shaped by a nasal-murmur formant (~270 Hz) with three
slightly detuned voices. Glass: C# major pentatonic in just intonation,
816 Hz - 2.2 kHz, windchime-tube partials doubled for shimmer.
Balance: hum and bass about 4 LU louder than the glass; ~60% of the energy
below 150 Hz; the hum's own overtones carry it on phone speakers.
"""
import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt

SR = 48000
EXCITER_GAIN = 0.4
CHIME_LEVEL = 0.3
OM = 136.1
ROOT_BASS = OM / 2            # 68.05 Hz
CHIME_BASE = OM * 8           # 1088.8 Hz (C#6)
PENTA = {"C#": 1.0, "D#": 9 / 8, "F": 5 / 4, "G#": 3 / 2, "A#": 5 / 3}

# Free-free tube modes give the inharmonic "windchime" colour.
CHIME_RATIOS = [1.0, 2.756, 5.404, 8.933]
CHIME_AMPS = [1.0, 0.42, 0.20, 0.07]
CHIME_TAUS = [3.6, 1.5, 0.55, 0.22]   # seconds; higher partials die faster


def note(name, octave_shift=0):
    return CHIME_BASE * PENTA[name] * (2.0 ** octave_shift)


def t_axis(dur):
    return np.arange(int(dur * SR)) / SR


def pan(mono, p):
    """Equal-power pan, p in [-1, 1]."""
    a = (p + 1) * np.pi / 4
    return np.stack([mono * np.cos(a), mono * np.sin(a)])


def lowpass(x, fc, order=2):
    return sosfilt(butter(order, fc, "low", fs=SR, output="sos"), x, axis=-1)


def highpass(x, fc, order=2):
    return sosfilt(butter(order, fc, "high", fs=SR, output="sos"), x, axis=-1)


def glass_chime(freq, dur, rng, decay=1.0):
    """One glass windchime strike."""
    t = t_axis(dur)
    out = np.zeros_like(t)
    for r, a, tau in zip(CHIME_RATIOS, CHIME_AMPS, CHIME_TAUS):
        f = freq * r
        if f > 17000:
            continue
        # two slightly detuned voices per mode -> glassy shimmer / beating
        det = f * 0.0009
        ph1, ph2 = rng.uniform(0, 2 * np.pi, 2)
        env = np.exp(-t / (tau * decay))
        out += a * env * 0.5 * (np.sin(2 * np.pi * (f - det / 2) * t + ph1)
                                + np.sin(2 * np.pi * (f + det / 2) * t + ph2))
    # 1.5 ms attack so the strike is crisp but click-free
    att = int(0.0015 * SR)
    out[:att] *= np.sin(np.linspace(0, np.pi / 2, att)) ** 2
    # tiny glass "tink" transient
    n = int(0.006 * SR)
    tink = highpass(rng.standard_normal(n), 6000) * np.exp(-np.arange(n) / (0.0012 * SR))
    out[:n] += 0.10 * tink
    return out


def bass_swell(dur, rise, peak_at, tail_tau):
    """Sustained Om-like drone with harmonics, swelling up to the bloom."""
    t = t_axis(dur)
    harmonics = [(1, 1.0), (2, 0.85), (3, 0.62), (4, 0.45), (5, 0.28), (6, 0.16), (8, 0.06)]
    x = np.zeros_like(t)
    for h, a in harmonics:
        f = ROOT_BASS * h
        # second voice 0.25 Hz apart gives slow, breathing movement
        x += a * 0.5 * (np.sin(2 * np.pi * f * t) + np.sin(2 * np.pi * (f + 0.25) * t + 0.7))
    x /= np.max(np.abs(x))
    x = np.tanh(1.6 * x) / np.tanh(1.6)            # warm saturation, not a buzz
    env = np.where(t < peak_at,
                   (np.clip(t / rise, 0, 1)) ** 2.2,
                   np.exp(-(t - peak_at) / tail_tau))
    env = np.minimum(env, 1.0)
    return x * env


def bass_bloom(dur, tail_tau):
    """Sub drop at the moment the mesh comes alive."""
    t = t_axis(dur)
    f = ROOT_BASS + (84.0 - ROOT_BASS) * np.exp(-t / 0.06)    # 84 Hz -> 68.05 Hz glide
    phase = 2 * np.pi * np.cumsum(f) / SR
    body = (np.sin(phase) + 0.70 * np.sin(2 * phase) + 0.45 * np.sin(3 * phase)
            + 0.25 * np.sin(4 * phase) + 0.12 * np.sin(5 * phase))
    sub = 0.35 * np.sin(phase / 2)                              # 34 Hz octave below
    att = 1 - np.exp(-t / 0.006)
    env = att * np.exp(-t / tail_tau)
    return (body + sub) * env


def breath(dur, peak_at, rng):
    """Soft filtered air rising into the bloom."""
    t = t_axis(dur)
    n = rng.standard_normal((2, len(t)))
    n = lowpass(highpass(n, 300), 2500)
    env = np.where(t < peak_at, (t / peak_at) ** 3, np.exp(-(t - peak_at) / 0.25))
    return n * env * 0.05


def reverb_ir(rt60, rng, predelay=0.022):
    """Stereo synthetic hall: decorrelated noise, highs decay faster than lows."""
    n = int(rt60 * 1.2 * SR)
    t = np.arange(n) / SR
    k = 6.91 / rt60
    noise = rng.standard_normal((2, n))
    lo = lowpass(noise, 1800) * np.exp(-k * t)
    hi = highpass(noise, 1800) * np.exp(-k * 1.8 * t)
    ir = lo + 0.6 * hi
    ir = np.concatenate([np.zeros((2, int(predelay * SR))), ir], axis=1)
    return ir / np.sqrt(np.sum(ir ** 2, axis=1, keepdims=True))


def place(bus, sig, start, taper=0.04):
    """Add sig into bus at start; taper its tail so a cut-off layer never clicks."""
    sig = np.array(sig, dtype=float, copy=True)
    k = min(int(taper * SR), sig.shape[-1])
    sig[..., -k:] *= np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    i = int(start * SR)
    j = min(bus.shape[-1], i + sig.shape[-1])
    bus[..., i:j] += sig[..., : j - i]


def heartbeat_thump(dur, f0, tau, glide=1.6, sub=0.5, gain=1.0):
    """One heart thump: low sine with a fast pitch drop, chest thud, sub octave."""
    t = t_axis(dur)
    f = f0 * (1 + (glide - 1) * np.exp(-t / 0.035))
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) + 0.55 * np.sin(2 * ph) + 0.25 * np.sin(3 * ph) + sub * np.sin(ph / 2)
    env = (1 - np.exp(-t / 0.004)) * np.exp(-t / tau)
    return gain * body * env


def chest_thud(dur, tau, rng):
    n = int(dur * SR)
    x = lowpass(rng.standard_normal(n), 140, order=4)
    t = np.arange(n) / SR
    return x * (1 - np.exp(-t / 0.003)) * np.exp(-t / tau) * 0.6


def hum(freq, dur, attack, release_tau, rng, voices=3, sub=0.8):
    """A deep hummed 'mmm': harmonic source shaped by a nasal-murmur formant,
    a small chorus of slightly detuned voices, and a sine an octave below."""
    t = t_axis(dur)
    out = np.zeros_like(t)
    vib = 1 + 0.0025 * np.sin(2 * np.pi * 4.8 * t + rng.uniform(0, 6.28))
    for v in range(voices):
        cents = (v - (voices - 1) / 2) * 4.0
        f0 = freq * 2 ** (cents / 1200)
        ph = 2 * np.pi * np.cumsum(f0 * vib) / SR + rng.uniform(0, 6.28)
        k = 1
        while f0 * k < 4000:
            fk = f0 * k
            src = k ** -1.1
            formant = 1.0 / (1 + ((fk - 270) / 110) ** 2)            # nasal murmur ~270 Hz
            body = 0.35 / (1 + (fk / 180) ** 2)                      # chest warmth
            closure = 1.0 / (1 + (fk / 900) ** 4)                    # closed lips: highs fade
            out += src * (formant + body) * closure * np.sin(k * ph)
            k += 1
    out /= voices
    out += sub * np.sin(2 * np.pi * np.cumsum(np.full_like(t, freq / 2)) / SR)
    env = np.clip(t / attack, 0, 1) ** 1.5 * np.exp(-np.maximum(t - attack, 0) / release_tau)
    return out * env


def render(version="full", seed=1361, stems=False):
    """Heartbeat of three hummed notes, then glass.

    full : lub (C#2) - dub (G#2) ... the big beat, a long hum on C#3 = 136.1 Hz
           with sub octaves under it, which releases a glass-chime cascade
           resolving on a chord. ~6.2 s.
    short: the same three-note heartbeat, tighter, with a short cascade. ~3.6 s.
    """
    rng = np.random.default_rng(seed)
    n1, n2, n3 = ROOT_BASS, ROOT_BASS * 1.5, OM          # C#2, G#2, C#3
    if version == "full":
        total = 6.2
        hums = [  # (time, freq, dur, attack, release, gain, thump_gain)
            (0.00, n1, 0.60, 0.035, 0.16, 0.80, 0.85),
            (0.28, n2, 0.60, 0.030, 0.13, 0.70, 0.65),
            (0.95, n3, 5.20, 0.050, 1.60, 0.95, 1.00),
        ]
        cascade = [
            (1.15, "G#", -1, -0.55, 0.55), (1.28, "C#", 0, 0.40, 0.58),
            (1.40, "D#", 0, -0.25, 0.56), (1.50, "F", 0, 0.65, 0.54),
            (1.59, "G#", 0, -0.70, 0.52), (1.67, "A#", 0, 0.20, 0.50),
            (1.74, "C#", 1, -0.10, 0.48), (1.80, "D#", 1, 0.50, 0.38),
        ]
        chord_t = 1.95
        chord = [("C#", 0, -0.30, 0.80), ("G#", 0, 0.30, 0.70),
                 ("C#", 1, 0.00, 0.55), ("F", 1, 0.15, 0.22)]
        rt, chime_decay = 2.6, 1.0
    else:
        total = 3.6
        hums = [
            (0.00, n1, 0.50, 0.030, 0.13, 0.80, 0.85),
            (0.22, n2, 0.50, 0.025, 0.11, 0.70, 0.65),
            (0.66, n3, 2.90, 0.040, 0.90, 0.95, 1.00),
        ]
        cascade = [(0.80, "C#", 0, -0.45, 0.55), (0.90, "F", 0, 0.45, 0.55),
                   (0.99, "G#", 0, -0.20, 0.52), (1.07, "C#", 1, 0.30, 0.45)]
        chord_t = 1.18
        chord = [("C#", 0, -0.30, 0.80), ("G#", 0, 0.30, 0.70), ("C#", 1, 0.0, 0.50)]
        rt, chime_decay = 1.7, 0.7

    n = int(total * SR)
    chimes = np.zeros((2, n))
    bass = np.zeros((2, n))

    for i, (t0, f, d, att, rel, g, tg) in enumerate(hums):
        h = hum(f, min(d, total - t0), att, rel, rng)
        place(bass, pan(h * g, 0), t0)
        # heart thump at the start of every hum, rooted on C#2 / C#1
        big = i == len(hums) - 1
        th = heartbeat_thump(1.2 if big else 0.6, ROOT_BASS, 0.30 if big else 0.10,
                             glide=1.6, sub=0.7 if big else 0.5, gain=tg)
        th += chest_thud(len(th) / SR, 0.12 if big else 0.07, rng) * tg
        place(bass, pan(th, 0), t0)
    # sub foundation under the last hum: the Om one and two octaves down
    t3 = hums[-1][0]
    sub = bass_swell(total - t3, 0.15, 0.15, 2.0 if version == "full" else 1.1) * 0.45
    place(bass, pan(sub, 0), t3)

    for t0, nm, octv, p, g in cascade:
        c = glass_chime(note(nm, octv), total - t0, rng, decay=chime_decay * 0.8)
        place(chimes, pan(c * g, p), t0)
    for nm, octv, p, g in chord:
        c = glass_chime(note(nm, octv), total - chord_t, rng, decay=chime_decay * 1.3)
        place(chimes, pan(c * g, p), chord_t)

    pk = np.max(np.abs(bass))
    exc = highpass(lowpass(np.tanh(3.0 * bass / pk), 700, order=4), 180, order=4)
    bass += EXCITER_GAIN * exc * pk

    ir = reverb_ir(rt, rng)
    wet_c = np.stack([fftconvolve(chimes[i], ir[i])[:n] for i in range(2)])
    wet_b = np.stack([fftconvolve(lowpass(bass[i], 500), ir[i])[:n] for i in range(2)])
    glass_bus = CHIME_LEVEL * (0.78 * chimes + 0.42 * wet_c)
    bass_bus = bass + 0.10 * wet_b
    mix = glass_bus + bass_bus

    mix = highpass(mix, 22, order=2)
    scale = 0.7 / np.max(np.abs(mix))
    if stems:
        return glass_bus * scale, bass_bus * scale
    mix *= scale
    mix = np.tanh(1.3 * mix) / np.tanh(1.3)
    fade = int(0.45 * SR)
    mix[:, -fade:] *= np.cos(np.linspace(0, np.pi / 2, fade)) ** 2
    return finalize(mix)


def finalize(mix, target_lufs=-16.0, ceiling_db=-1.0):
    """Hit a UI-sound loudness target without exceeding the peak ceiling."""
    try:
        import pyloudnorm as pyln
        cur = pyln.Meter(SR).integrated_loudness(mix.T)
        mix = mix * 10 ** ((target_lufs - cur) / 20)
    except ImportError:
        pass
    ceiling = 10 ** (ceiling_db / 20)
    pk = np.max(np.abs(mix))
    if pk > ceiling:
        mix *= ceiling / pk
    return mix


if __name__ == "__main__":
    import sys
    import wave
    outdir = sys.argv[1] if len(sys.argv) > 1 else "."
    for v in ("full", "short"):
        x = render(v)
        pcm = np.clip(x.T, -1, 1)
        i24 = (pcm * (2 ** 23 - 1)).astype(np.int32)
        b = np.stack([(i24 >> s) & 0xFF for s in (0, 8, 16)], axis=-1).astype(np.uint8).tobytes()
        path = f"{outdir}/brahma_startup_{v}.wav"
        with wave.open(path, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(3)
            w.setframerate(SR)
            w.writeframes(b)
        print(path, f"{x.shape[1] / SR:.2f}s")
