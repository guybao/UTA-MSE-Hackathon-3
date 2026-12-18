"""
cafm_defects.py - drift correction, defect detection/tracking and I-V extraction for
bias-dependent conductive-AFM (cAFM) image series (Asylum Research .ibw files).

Pipeline (no prior knowledge of defect positions or characteristic biases):
  1. load_series      : read IBW files, parse bias/scan size/time from the wave note, orient images.
  2. estimate_drift   : rigid per-frame drift. Uses the atomic lattice (Bragg-peak phases in the
                        deflection channel) when one is resolved; otherwise a graph of pairwise
                        sign-agnostic normalised cross-correlations of destriped current maps,
                        solved by robust least squares with a temporal smoothness prior.
  3. detect_defects   : drift-aligned per-bias significance maps (repeat-scan noise) are combined
                        into an anomaly score; Laplacian-of-Gaussian blobs = defect candidates.
  4. track_defects    : per frame, each defect is re-localised near its drift-predicted position;
                        frames where it cannot be found fall back to the drift model and are flagged.
  5. extract_iv       : core-disk vs same-scan-line annulus background currents from the RAW
                        current (no resampling), with an empirical null (random background sites)
                        giving a significance z for "defect distinguishable from surroundings".
  6. summarize_iv     : per-bias averages of the repeat scans, dI/dV (Savitzky-Golay), flags and
                        candidate in-gap ranges.

Requires: numpy, scipy, pandas, scikit-image, igor2 (pip install igor2).
"""
from __future__ import annotations

import datetime
import glob
import os
import re
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd
from numpy.fft import fft2, ifft2, fftshift
from scipy import ndimage as ndi
from scipy.signal import savgol_filter


# ----------------------------------------------------------------------------- configuration
@dataclass
class Config:
    current_channel: str = "CurrentTrace"
    lattice_channel: str = "DeflectionTrace"
    noise_floor_A: float = 5e-12        # below 10x this line median, levelling is additive not ratio
    sat_A: float = 20e-9                # amplifier limit (README: +-20 nA)
    lp_nm: float = 0.3                  # feature-map low-pass sigma
    hp_nm: float = 4.0                  # feature-map high-pass sigma
    max_step_nm: float = 4.0            # bound on |shift| searched between any two frames
    pair_z_min: float = 6.0             # NCC peak significance (vs rotated-frame null) to keep a pair
    short_lag: int = 3                  # always-tested lags (frames)
    smooth_lam: float = 10.0            # drift 2nd-difference penalty (px^-1)
    lattice_snr_min: float = 3.0        # Bragg peak SNR in the frame-median power spectrum
    lattice_sigma_px: float = 0.25      # assumed precision of one lattice-phase step
    use_lattice: bool = True
    # detection
    blob_min_nm: float = 0.6
    blob_max_nm: float = 3.0
    detect_z: float = 8.0               # robust z of anomaly score for a defect
    persist_z: float = 5.0              # matched-filter |Z| that counts a bias group as 'significant'
    persist_run: int = 8                # ... needed in >= this many CONSECUTIVE bias groups (0.8 V)
    merge_k: float = 2.5                # weaker blob within merge_k*(s1+s2) of a stronger one is merged
    border_nm: float = 0.8
    # tracking
    track_snr: float = 5.0
    # I-V
    core_k: float = 1.0                 # core radius  = core_k * blob sigma
    ann_in_k: float = 2.5               # annulus inner radius = ann_in_k * sigma
    ann_out_k: float = 4.0              # annulus outer radius
    min_core_px: float = 2.0
    n_null: int = 80
    z_distinct: float = 3.0             # |z| below this: defect indistinguishable from surroundings
    gap_threshold_A: float = 50e-12     # |background current| below this = surface low-conduction window
    savgol_window: int = 5
    savgol_order: int = 2


CHANNEL_NAMES = ["HeightTrace", "HeightRetrace", "DeflectionTrace", "DeflectionRetrace",
                 "ZSensorTrace", "ZSensorRetrace", "CurrentTrace", "CurrentRetrace"]


# ----------------------------------------------------------------------------- I/O
def parse_note(note: str) -> dict:
    d = {}
    for line in note.replace("\r", "\n").split("\n"):
        if ":" in line:
            k, v = line.split(":", 1)
            d[k.strip()] = v.strip()
    return d


def _f(d, k):
    try:
        return float(d[k])
    except (KeyError, ValueError):
        return np.nan


def load_ibw(path):
    """Return dict(images={channel: 2-D array [y, x]}, note=dict). Igor stores wData as [x, y, layer];
    images are transposed so that rows are scan lines (y) and columns the fast axis (x);
    display with origin='lower'."""
    from igor2 import binarywave
    w = binarywave.load(path)["wave"]
    data = np.asarray(w["wData"])
    labels = [l.decode("latin-1") for l in w["labels"][2][1:]] if len(w["labels"]) > 2 and len(w["labels"][2]) > 1 else CHANNEL_NAMES
    note = parse_note(w["note"].decode("latin-1"))
    n_pts = int(_f(note, "ScanPoints")) if np.isfinite(_f(note, "ScanPoints")) else data.shape[0]
    n_lin = int(_f(note, "ScanLines")) if np.isfinite(_f(note, "ScanLines")) else data.shape[1]
    if data.shape[:2] != (n_pts, n_lin):
        raise ValueError(f"{path}: array {data.shape} does not match ScanPoints/ScanLines {n_pts}x{n_lin}")
    imgs = {lab: data[:, :, i].T.astype(np.float32) for i, lab in enumerate(labels)}
    return dict(images=imgs, note=note)


def load_series(folder, channels=("CurrentTrace", "CurrentRetrace", "DeflectionTrace", "HeightTrace")):
    """Load every *.ibw in folder (sorted by file number). Returns (meta DataFrame, {channel: (N,H,W)})."""
    files = sorted(glob.glob(os.path.join(folder, "*.ibw")),
                   key=lambda f: int(re.search(r"(\d+)\.ibw$", f).group(1)))
    if not files:
        raise FileNotFoundError(f"no .ibw files in {folder}")
    rows, stacks = [], {c: [] for c in channels}
    for i, f in enumerate(files):
        r = load_ibw(f)
        n = r["note"]
        try:
            t = datetime.datetime.strptime(n["Date"] + " " + n["Time"], "%Y-%m-%d %I:%M:%S %p")
        except (KeyError, ValueError):
            t = pd.NaT
        img0 = r["images"][channels[0]]
        rows.append(dict(frame=i, file=os.path.basename(f), num=int(re.search(r"(\d+)\.ibw$", f).group(1)),
                         bias=_f(n, "SurfaceVoltage"), time=t, scan_size_m=_f(n, "ScanSize"),
                         n_px=img0.shape[1], scan_down=_f(n, "ScanDown"), scan_rate_hz=_f(n, "ScanRate"),
                         x_offset_m=_f(n, "XOffset"), y_offset_m=_f(n, "YOffset"), scan_angle=_f(n, "ScanAngle")))
        for c in channels:
            stacks[c].append(r["images"][c])
    meta = pd.DataFrame(rows)
    meta["px_nm"] = meta.scan_size_m * 1e9 / meta.n_px
    meta["t_s"] = (meta.time - meta.time.min()).dt.total_seconds()
    if meta.px_nm.nunique() != 1 or meta.scan_angle.nunique() != 1:
        raise ValueError("scan size / angle changes within the series; split it first")
    return meta, {c: np.array(v) for c, v in stacks.items()}


# ----------------------------------------------------------------------------- preprocessing
def destripe(img, noise_floor_A=5e-12, k=4, n_iter=2):
    """Remove scan-line (row) gain or offset jumps by comparing each line with a vertical running
    median of its neighbours; structure extending over > 2k+1 lines is preserved.
    Ratio (gain) correction when the line currents are well above the noise floor, else additive."""
    im = img.astype(np.float64).copy()
    ratio = np.median(np.abs(np.median(im, axis=1))) > 10 * noise_floor_A
    for _ in range(n_iter):
        S = ndi.median_filter(im, size=(2 * k + 1, 1), mode="nearest")
        if ratio:
            a = np.median(im / np.where(np.abs(S) > 1e-30, S, 1e-30), axis=1, keepdims=True)
            im = im / a
        else:
            im = im - np.median(im - S, axis=1, keepdims=True)
    return im, ratio


def plane_level(im):
    y, x = np.mgrid[:im.shape[0], :im.shape[1]]
    A = np.c_[np.ones(im.size), x.ravel(), y.ravel()]
    c, *_ = np.linalg.lstsq(A, im.ravel(), rcond=None)
    return im - (A @ c).reshape(im.shape)


def feature_map(img, px_nm, cfg: Config):
    """Destriped, band-passed current map in approximate noise units.
    Sign convention: positive = larger |current| than the frame median in ratio mode
    (|I| >> noise floor), and positive = higher signed current in additive mode."""
    im, ratio = destripe(img, cfg.noise_floor_A)
    if ratio:
        im = im / np.median(im) - 1          # dividing by a negative median keeps 'more conduction' positive
    im = plane_level(im)
    hf = im - ndi.gaussian_filter(im, 1.0)
    im = im / (np.median(np.abs(hf)) * 1.4826 * 2 + 1e-30)
    im = np.clip(im, -50, 50)
    return ndi.gaussian_filter(im, cfg.lp_nm / px_nm) - ndi.gaussian_filter(im, cfg.hp_nm / px_nm, mode="reflect")


# ----------------------------------------------------------------------------- registration
def ncc_shift(a, b, maxshift):
    """Bounded, sign-agnostic normalised cross-correlation. Returns (dy, dx, peak, sign) with
    b(r) ~ sign * a(r - s), s = (dy, dx) in px (sub-pixel by parabolic interpolation)."""
    n0, n1 = a.shape
    w = np.outer(np.hanning(n0), np.hanning(n1))
    A = (a - a.mean()) * w
    B = (b - b.mean()) * w
    A /= np.sqrt((A ** 2).sum()) + 1e-30
    B /= np.sqrt((B ** 2).sum()) + 1e-30
    xc = fftshift(np.real(ifft2(fft2(B) * np.conj(fft2(A)))))
    c0, c1 = n0 // 2, n1 // 2
    win = xc[c0 - maxshift:c0 + maxshift + 1, c1 - maxshift:c1 + maxshift + 1]
    best = max(((sg * win).max(), sg) for sg in (1, -1))
    pk, sg = best
    wv = sg * win
    iy, ix = np.unravel_index(np.argmax(wv), wv.shape)

    def par(fm, f0, fp):
        d = fm - 2 * f0 + fp
        return 0.0 if d >= 0 else 0.5 * (fm - fp) / d

    oy = par(wv[iy - 1, ix], wv[iy, ix], wv[iy + 1, ix]) if 0 < iy < wv.shape[0] - 1 else 0.0
    ox = par(wv[iy, ix - 1], wv[iy, ix], wv[iy, ix + 1]) if 0 < ix < wv.shape[1] - 1 else 0.0
    return iy - maxshift + oy, ix - maxshift + ox, pk, sg


def null_peaks(M, maxshift, n=40, seed=0):
    """NCC peak values for unrelated content (frame vs a 90-degree-rotated other frame)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i, j = rng.choice(len(M), 2, replace=False)
        out.append(ncc_shift(M[i], np.rot90(M[j]), maxshift)[2])
    return np.array(out)


def current_pair_measurements(M, maxshift, cfg: Config):
    """Pairwise shifts: all short lags, then all pairs among frames that have significant features."""
    N = len(M)
    nul = null_peaks(M, maxshift)
    mu, sd = nul.mean(), nul.std() + 1e-6
    res = {}

    def do(i, j):
        if (i, j) not in res:
            dy, dx, pk, sg = ncc_shift(M[i], M[j], maxshift)
            res[(i, j)] = (dy, dx, pk, (pk - mu) / sd, sg)
        return res[(i, j)]

    for i in range(N):
        for lag in range(1, cfg.short_lag + 1):
            if i + lag < N:
                do(i, i + lag)
    feat = np.zeros(N, bool)
    for (i, j), v in res.items():
        if v[3] >= cfg.pair_z_min:
            feat[i] = feat[j] = True
    fi = np.where(feat)[0]
    for a in range(len(fi)):
        for b in range(a + 1, len(fi)):
            do(fi[a], fi[b])
    meas = [(i, j, v[0], v[1], 0.3 + 3.0 / (v[3] - cfg.pair_z_min + 1))
            for (i, j), v in res.items()
            if v[3] >= cfg.pair_z_min and abs(v[0]) < maxshift - 1 and abs(v[1]) < maxshift - 1]
    table = pd.DataFrame([(i, j, *v) for (i, j), v in res.items()], columns=["i", "j", "dy", "dx", "peak", "z", "sign"])
    return meas, table, feat, (mu, sd)


def detect_lattice(stack, cfg: Config):
    """Bragg peaks present in the frame-median power spectrum of a topography-type channel.
    Returns [(ky, kx, snr), ...] (upper half-plane, strongest first) or []."""
    n0, n1 = stack.shape[1:]
    w = np.outer(np.hanning(n0), np.hanning(n1))
    P = []
    for im in stack:
        d = im - np.median(im, axis=1, keepdims=True)
        F = np.abs(fftshift(fft2((d - d.mean()) * w)))
        F[:, n1 // 2 - 2:n1 // 2 + 3] = 0            # scan-line noise lives at k_x ~ 0
        F[n0 // 2 - 3:n0 // 2 + 4, n1 // 2 - 3:n1 // 2 + 4] = 0
        P.append(F)
    P = np.median(np.array(P), axis=0)
    snr = P / (ndi.median_filter(P, 15) + 1e-30)
    lab, nl = ndi.label(snr > cfg.lattice_snr_min)
    peaks = []
    for c in ndi.center_of_mass(snr, lab, range(1, nl + 1)):
        ky, kx = c[0] - n0 // 2, c[1] - n1 // 2
        if (ky > 0 or (ky == 0 and kx > 0)) and np.hypot(ky, kx) > 6:
            peaks.append((ky, kx, snr[int(round(c[0])), int(round(c[1]))]))
    return sorted(peaks, key=lambda p: -p[2])[:3]


def lattice_measurements(stack, peaks, cfg: Config):
    """Frame-to-frame shifts from the phases of two non-collinear Bragg peaks. Valid while the
    displacement between consecutive frames is < half a lattice period along each g."""
    if len(peaks) < 2:
        return [], None
    v = np.array([[p[0], p[1]] for p in peaks[:2]])
    if abs(np.linalg.det(v)) / np.prod(np.linalg.norm(v, axis=1)) < 0.5:
        return [], None
    n0, n1 = stack.shape[1:]
    w = np.outer(np.hanning(n0), np.hanning(n1))
    yy, xx = np.mgrid[:n0, :n1]
    E = [np.exp(-2j * np.pi * (ky * yy / n0 + kx * xx / n1)) for ky, kx in v]
    C = np.zeros((len(stack), 2), complex)
    for f, im in enumerate(stack):
        d = im - np.median(im, axis=1, keepdims=True)
        d = (d - d.mean()) * w
        C[f] = [(d * e).sum() for e in E]
    gv = 2 * np.pi * np.c_[v[:, 0] / n0, v[:, 1] / n1]
    amp = np.abs(C) / np.median(np.abs(C), axis=0)
    meas, steps = [], []
    for i in range(len(C) - 1):
        ph = np.angle(C[i + 1] * np.conj(C[i]))
        dy, dx = np.linalg.solve(gv, -ph)
        a = max(min(amp[i].min(), amp[i + 1].min()), 0.1)     # weak Bragg peak -> noisy phase
        meas.append((i, i + 1, dy, dx, cfg.lattice_sigma_px / a))
        steps.append(np.abs(ph).max() / np.pi)     # fraction of the unwrapping limit used
    qc = dict(period_px=[float(n0 / np.hypot(a, b)) for a, b in v], max_phase_step_frac=float(np.max(steps)),
              amp_cv=(np.abs(C).std(0) / np.abs(C).mean(0)).round(3).tolist())
    return meas, qc


def solve_drift(N, rel=(), absol=(), lam=10.0, n_iter=10, huber=1.5):
    """Robust (Huber-IRLS) least squares for per-frame drift d (N,2) [px].
    rel  : (i, j, dy, dx, sigma) meaning d_j - d_i ;   absol: (k, dy, dx, sigma) meaning d_k.
    A second-difference penalty lam carries the solution through frames without measurements.
    Gauge (no absolute measurement): d_0 = 0."""
    rel, absol = list(rel), list(absol)
    nr, na = len(rel), len(absol)
    obs = np.array([[m[2], m[3]] for m in rel] + [[m[1], m[2]] for m in absol]).reshape(-1, 2)
    sig = np.array([m[4] for m in rel] + [m[3] for m in absol])
    rw = np.ones(nr + na)
    r = np.zeros(nr + na)
    d = np.zeros((N, 2))
    for _ in range(n_iter):
        A = np.zeros((nr + na + N - 2 + 1, N))
        for q, m in enumerate(rel):
            A[q, m[1]] += 1
            A[q, m[0]] -= 1
        for q, m in enumerate(absol):
            A[nr + q, m[0]] = 1
        W = np.sqrt(rw) / sig
        A[:nr + na] *= W[:, None]
        k = np.arange(N - 2)
        A[nr + na + k, k] = lam
        A[nr + na + k, k + 1] = -2 * lam
        A[nr + na + k, k + 2] = lam
        if na == 0:
            A[-1, 0] = 1e3
        for c in range(2):
            b = np.zeros(A.shape[0])
            b[:nr + na] = obs[:, c] * W
            d[:, c] = np.linalg.lstsq(A, b, rcond=None)[0]
        pred = np.array([d[m[1]] - d[m[0]] for m in rel] + [d[m[0]] for m in absol]).reshape(-1, 2)
        r = np.hypot(*(pred - obs).T) / sig
        rw = np.where(r <= huber, 1.0, huber / np.maximum(r, 1e-9))
    return d, r, rw


def estimate_drift(meta, stacks, FM, cfg: Config):
    """Per-frame drift d[k] = (dy, dx) in px of the sample relative to frame 0:
    a feature at true position R appears at R + d[k] in frame k."""
    px = meta.px_nm.iloc[0]
    N = len(meta)
    out = dict(method=None, lattice=None, pairs=None)
    peaks = detect_lattice(stacks[cfg.lattice_channel].astype(np.float64), cfg) if (cfg.use_lattice and cfg.lattice_channel in stacks) else []
    lat, qc = lattice_measurements(stacks[cfg.lattice_channel].astype(np.float64), peaks, cfg) if len(peaks) >= 2 else ([], None)
    constrained = np.zeros(N, bool)
    if lat:
        d, r, rw = solve_drift(N, rel=lat, lam=cfg.smooth_lam)
        out.update(method="lattice-phase chain", lattice=dict(peaks=[(float(a), float(b), float(s)) for a, b, s in peaks], **qc))
        constrained[:] = True
    else:
        maxshift = max(3, int(round(cfg.max_step_nm / px)))
        meas, table, feat, nul = current_pair_measurements(FM, maxshift, cfg)
        d, r, rw = solve_drift(N, rel=meas, lam=cfg.smooth_lam)
        for m in meas:
            constrained[m[0]] = constrained[m[1]] = True
        out.update(method="current NCC graph", pairs=dict(n_kept=len(meas), n_tested=len(table),
                                                           null_mean=float(nul[0]), null_sd=float(nul[1]),
                                                           frac_downweighted=float((rw < 1).mean()) if len(rw) else np.nan))
        out["pair_table"] = table
    out["d"] = d
    out["constrained"] = constrained
    return out


def apply_shift(stack, d, order=1, border_px=0):
    """Resample frames into the frame-0 coordinate system (used for detection only).
    valid marks pixels that came from inside the raw frame, at least border_px from its edge
    (filter edge effects are excluded)."""
    out = np.empty(stack.shape, np.float64)
    valid = np.empty(stack.shape, bool)
    inner = np.zeros(stack.shape[1:])
    b = int(border_px)
    inner[b:inner.shape[0] - b, b:inner.shape[1] - b] = 1
    for k in range(len(stack)):
        out[k] = ndi.shift(stack[k].astype(np.float64), -d[k], order=order, mode="nearest")
        valid[k] = ndi.shift(inner, -d[k], order=0, mode="constant", cval=0) > 0.5
    return out, valid


# ----------------------------------------------------------------------------- detection
def bias_groups(bias):
    """Consecutive frames at the same bias -> [(bias, [frame indices]), ...] in sweep order."""
    groups = []
    for k, b in enumerate(np.round(np.asarray(bias, float), 3)):
        if groups and np.isclose(groups[-1][0], b):
            groups[-1][1].append(k)
        else:
            groups.append((float(b), [k]))
    return groups


def significance_maps(Al, valid, groups):
    """Per bias: mean of repeat scans divided by the repeat-scan noise (robust)."""
    Z = np.full((len(groups),) + Al.shape[1:], np.nan)
    noise = []
    for q, (b, ks) in enumerate(groups):
        vv = valid[ks].all(0)
        if len(ks) >= 2:
            diff = Al[ks[0]] - Al[ks[1]]
            sd1 = np.median(np.abs(diff[vv] - np.median(diff[vv]))) * 1.4826 / np.sqrt(2)
        else:   # single scan: fine-scale residual as a (conservative) noise proxy
            rr = Al[ks[0]] - ndi.gaussian_filter(Al[ks[0]], 2)
            sd1 = np.median(np.abs(rr[vv])) * 1.4826 * 1.5
        z = Al[ks].mean(0) / (sd1 / np.sqrt(len(ks)) + 1e-30)
        z[~vv] = np.nan
        Z[q] = z
        noise.append(sd1)
    return Z, np.array(noise)


def anomaly_score(Z, clip=15.0):
    Zc = np.clip(Z, -clip, clip)
    n = np.isfinite(Zc).sum(0)
    S = np.sqrt(np.nansum(Zc ** 2, 0) / np.maximum(n, 1))
    S[n < 0.5 * Z.shape[0]] = np.nan
    return S


def detect_defects(S, Z, px_nm, cfg: Config):
    """LoG blobs of the robust-z anomaly score; strongest-first non-maximum merging; persistence test."""
    from skimage.feature import blob_log
    v = np.isfinite(S)
    # background reference from the lower 60 % of the score, so that a defect covering a large part
    # of a small scan does not inflate the reference spread
    low = S[v][S[v] <= np.nanpercentile(S, 60)]
    med = np.median(low)
    mad = np.median(np.abs(low - med)) * 1.4826 * 1.6   # x1.6: lower-half MAD -> full-distribution scale
    Sz = np.where(v, (S - med) / mad, 0.0)
    blobs = blob_log(np.clip(Sz, 0, None), min_sigma=cfg.blob_min_nm / px_nm, max_sigma=cfg.blob_max_nm / px_nm,
                     num_sigma=12, threshold=cfg.detect_z / 5, overlap=0.5, exclude_border=False)
    b = cfg.border_nm / px_nm
    cand = []
    for y, x, s in blobs:
        iy, ix = int(round(y)), int(round(x))
        if not (b <= y < S.shape[0] - b and b <= x < S.shape[1] - b and v[iy, ix]):
            continue
        r = max(1, int(round(s)))
        peak = np.nanmax(Sz[max(0, iy - r):iy + r + 1, max(0, ix - r):ix + r + 1])
        zc = ndi.gaussian_filter(np.nan_to_num(Z), (0, s, s))[:, iy, ix] * np.sqrt(4 * np.pi) * s  # matched-filter gain
        sig = np.abs(zc) >= cfg.persist_z
        run, cur_run = 0, 0
        for f in sig:
            cur_run = cur_run + 1 if f else 0
            run = max(run, cur_run)
        cand.append(dict(y=float(y), x=float(x), sigma_px=float(s), peak_z=float(peak), n_bias_sig=int(sig.sum()), max_run=run))
    cand = sorted(cand, key=lambda c: -c["peak_z"])
    keep, merged = [], []
    for c in cand:
        if c["peak_z"] < cfg.detect_z or c["max_run"] < cfg.persist_run:
            continue
        near = [k for k in keep if np.hypot(c["y"] - k["y"], c["x"] - k["x"]) <= cfg.merge_k * (c["sigma_px"] + k["sigma_px"])]
        if near:
            merged.append(dict(c, merged_into=near[0]["defect_tmp"]))
        else:
            c["defect_tmp"] = f"D{len(keep) + 1}"
            keep.append(c)
    df = pd.DataFrame(keep, columns=["y", "x", "sigma_px", "peak_z", "n_bias_sig", "max_run"])
    df.insert(0, "defect", [f"D{i + 1}" for i in range(len(df))])
    df["y_nm"], df["x_nm"], df["sigma_nm"] = df.y * px_nm, df.x * px_nm, df.sigma_px * px_nm
    df = df.reset_index(drop=True)
    df.attrs["merged"] = merged          # weaker blobs absorbed into a stronger neighbour (e.g. amplifier undershoot)
    return df, Sz


# ----------------------------------------------------------------------------- tracking
def track_defects(FM, d, defects, cfg: Config):
    """Re-localise each defect in each (unaligned) feature map near R + d[k].
    Matched filter = Gaussian of the defect's blob sigma; |response| maximum within a radius of
    max(2 px, sigma) is accepted when its SNR (vs the filtered map's background spread) >= track_snr.
    Untracked frames take the offset interpolated (in time) from tracked neighbours, clipped."""
    N, H, W = FM.shape
    yy, xx = np.mgrid[:H, :W]
    rows = []
    if len(defects) == 0:
        return pd.DataFrame(columns=["defect", "frame", "oy", "ox", "snr", "sign", "tracked", "oy_used", "ox_used",
                                     "y_px", "x_px", "position_source"])
    for _, D in defects.iterrows():
        s = D.sigma_px
        rad = max(2.0, s)
        excl = np.zeros((H, W), bool)
        for _, E in defects.iterrows():   # background mask: away from every defect (frame-0 coords)
            excl |= (yy - E.y) ** 2 + (xx - E.x) ** 2 <= (cfg.ann_out_k * E.sigma_px) ** 2
        for k in range(N):
            f = ndi.gaussian_filter(FM[k], s)
            cy, cx = D.y + d[k, 0], D.x + d[k, 1]
            bgm = ~ndi.shift(excl.astype(float), d[k], order=0, mode="constant", cval=1).astype(bool)
            noise = np.median(np.abs(f[bgm] - np.median(f[bgm]))) * 1.4826 + 1e-30
            win = (yy - cy) ** 2 + (xx - cx) ** 2 <= rad ** 2
            inside = 0 <= cy < H and 0 <= cx < W
            if win.sum() == 0 or not inside:
                rows.append(dict(defect=D.defect, frame=k, oy=np.nan, ox=np.nan, snr=np.nan, sign=0, tracked=False))
                continue
            a = np.where(win, np.abs(f), -1)
            iy, ix = np.unravel_index(np.argmax(a), a.shape)
            wgt = np.where(win & (np.abs(f) >= 0.7 * np.abs(f[iy, ix])) & (np.sign(f) == np.sign(f[iy, ix])), np.abs(f), 0)
            py, px_ = ndi.center_of_mass(wgt) if wgt.sum() > 0 else (iy, ix)
            snr = abs(f[iy, ix]) / noise
            on_edge = np.hypot(py - cy, px_ - cx) > rad - 0.75
            rows.append(dict(defect=D.defect, frame=k, oy=py - cy, ox=px_ - cx, snr=snr, sign=int(np.sign(f[iy, ix])),
                             tracked=bool(snr >= cfg.track_snr and not on_edge)))
    T = pd.DataFrame(rows)
    out = []
    for name, g in T.groupby("defect", sort=False):
        g = g.sort_values("frame").copy()
        D = defects.set_index("defect").loc[name]
        lim = max(1.0, cfg.core_k * D.sigma_px)
        for c in ("oy", "ox"):
            good = g.tracked.values
            if good.sum() >= 1:
                use = np.interp(g.frame.values, g.frame.values[good], g[c].values[good])
            else:
                use = np.zeros(len(g))
            g[c + "_used"] = np.clip(np.where(good, g[c].values, use), -lim, lim)
        g["y_px"] = D.y + d[g.frame.values, 0] + g.oy_used
        g["x_px"] = D.x + d[g.frame.values, 1] + g.ox_used
        g["position_source"] = np.where(g.tracked, "tracked", "drift-model")
        out.append(g)
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------- I-V extraction
def _disk_offsets(r_in, r_out):
    R = int(np.ceil(r_out)) + 1
    oy, ox = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.hypot(oy, ox)
    m = (rr >= r_in) & (rr <= r_out)
    return oy[m], ox[m]


def _roi_stat(img, cy, cx, core, ann, excl_mask=None):
    """core mean, annulus median, and same-line paired contrast (mean over core rows of
    core-row mean minus annulus-row median). Pixels outside the frame are ignored."""
    H, W = img.shape
    iy0, ix0 = int(round(cy)), int(round(cx))

    def pix(off, use_excl):
        oy, ox = off
        y, x = oy + iy0, ox + ix0
        ok = (y >= 0) & (y < H) & (x >= 0) & (x < W)
        y, x = y[ok], x[ok]
        if use_excl and excl_mask is not None:
            ok2 = ~excl_mask[y, x]
            y, x = y[ok2], x[ok2]
        return y, x
    cyy, cxx = pix(core, False)       # the core is never cut by neighbours' exclusion zones
    ayy, axx = pix(ann, True)
    if len(cyy) == 0 or len(ayy) < 5:
        return np.nan, np.nan, np.nan, len(cyy), len(ayy), np.nan
    cv, av = img[cyy, cxx], img[ayy, axx]
    diffs, wts = [], []
    for y in np.unique(cyy):
        a_row = av[ayy == y]
        if len(a_row) >= 3:
            diffs.append(cv[cyy == y].mean() - np.median(a_row))
            wts.append((cyy == y).sum())
    paired = np.average(diffs, weights=wts) if diffs else cv.mean() - np.median(av)
    # conservative fallback noise: scatter of the per-row differences (includes real structure)
    row_sem = np.std(diffs, ddof=1) / np.sqrt(len(diffs)) if len(diffs) >= 3 else np.nan
    return cv.mean(), np.median(av), paired, len(cyy), len(ayy), row_sem


def extract_iv(cur, meta, defects, tracks, cfg: Config, offset_A=0.0, seed=0):
    """Per frame and defect: I_core, I_bg (A, offset-corrected), paired contrast dI, and an empirical
    null sd of dI from n_null random background sites in the same frame -> z = dI / sd_null."""
    rng = np.random.default_rng(seed)
    N, H, W = cur.shape
    yy, xx = np.mgrid[:H, :W]
    rows = []
    for _, D in defects.iterrows():
        rc = max(cfg.min_core_px, cfg.core_k * D.sigma_px)
        ri, ro = max(rc + 1.5, cfg.ann_in_k * D.sigma_px), max(rc + 4.0, cfg.ann_out_k * D.sigma_px)
        core, ann = _disk_offsets(0, rc), _disk_offsets(ri, ro)
        tr = tracks[tracks.defect == D.defect].set_index("frame")
        for k in range(N):
            img = cur[k].astype(np.float64) - offset_A
            # exclusion of every defect's neighbourhood (at this frame's positions) for annulus & null
            excl = np.zeros((H, W), bool)
            for _, E in defects.iterrows():
                if E.defect == D.defect:
                    continue
                te = tracks[(tracks.defect == E.defect) & (tracks.frame == k)].iloc[0]
                excl |= (yy - te.y_px) ** 2 + (xx - te.x_px) ** 2 <= (cfg.ann_in_k * E.sigma_px + rc) ** 2
            cy, cx = tr.loc[k, "y_px"], tr.loc[k, "x_px"]
            Ic, Ib, dI, nc, na, row_sem = _roi_stat(img, cy, cx, core, ann, excl)
            # null: random background centres. Their core must stay inside the frame and off every defect's
            # neighbourhood (radius ann_in); their annulus pixels skip those neighbourhoods. In a small scan
            # dominated by one defect the null annulus is partly outside the frame, which is allowed.
            allexcl = excl | ((yy - cy) ** 2 + (xx - cx) ** 2 <= ri ** 2)
            ok = ~ndi.binary_dilation(allexcl, iterations=int(np.ceil(rc)) + 1)
            m = int(np.ceil(rc)) + 1
            ok[:m, :] = ok[-m:, :] = ok[:, :m] = ok[:, -m:] = False
            cand = np.flatnonzero(ok)
            nulls = []
            if len(cand) > 10:
                for p in rng.choice(cand, size=min(cfg.n_null, len(cand)), replace=False):
                    nulls.append(_roi_stat(img, p // W, p % W, core, ann, allexcl)[2])
            nulls = np.array([v for v in nulls if np.isfinite(v)])
            if len(nulls) >= 20:
                sd, noise_src = np.median(np.abs(nulls - np.median(nulls))) * 1.4826, "background-null"
            else:   # field too small for background sites (e.g. one defect filling a 10 nm scan)
                sd, noise_src = row_sem, "row-scatter (conservative)"
            sat = np.mean(np.abs(cur[k][np.clip(np.round(cy + core[0]).astype(int), 0, H - 1),
                                        np.clip(np.round(cx + core[1]).astype(int), 0, W - 1)]) >= 0.99 * cfg.sat_A)
            rows.append(dict(defect=D.defect, frame=k, file=meta.file.iloc[k], bias=meta.bias.iloc[k], t_s=meta.t_s.iloc[k],
                             I_core=Ic, I_bg=Ib, dI=dI, null_sd=sd, noise_source=noise_src,
                             z=dI / sd if sd and np.isfinite(sd) and sd > 0 else np.nan,
                             n_core=nc, n_ann=na, core_in_field=bool(nc == len(core[0])), sat_frac=sat, r_core_px=rc, r_in_px=ri, r_out_px=ro,
                             tracked=bool(tr.loc[k, "tracked"]), track_snr=tr.loc[k, "snr"], y_px=cy, x_px=cx))
    return pd.DataFrame(rows)


def summarize_iv(fr, cfg: Config):
    """Per defect and bias (sweep order kept): repeat-averaged currents, combined significance,
    dI/dV, flags and in-gap candidates."""
    out = []
    for name, g in fr.groupby("defect", sort=False):
        groups = bias_groups(g.sort_values("frame").bias.values)
        gg = g.sort_values("frame").reset_index(drop=True)
        rows = []
        for b, ks in groups:
            s = gg.iloc[ks]
            n = len(s)
            dI = s.dI.mean()
            sd_comb = np.sqrt(np.nanmean(s.null_sd ** 2) / n)
            rep_diff = s.dI.iloc[0] - s.dI.iloc[1] if n >= 2 else np.nan
            rep_sd = np.sqrt(s.null_sd.iloc[0] ** 2 + s.null_sd.iloc[1] ** 2) if n >= 2 else np.nan
            rows.append(dict(defect=name, bias=b, n_scans=n, I_core=s.I_core.mean(), I_bg=s.I_bg.mean(),
                             dI=dI, dI_sem=sd_comb, z=dI / sd_comb if sd_comb > 0 else np.nan,
                             z_scan1=s.z.iloc[0], z_scan2=s.z.iloc[1] if n >= 2 else np.nan,
                             repeat_consistent=bool(abs(rep_diff) <= 3 * rep_sd) if n >= 2 else np.nan,
                             frac_tracked=s.tracked.mean(), roi_in_field=bool(s.core_in_field.all()),
                             saturated=bool((s.sat_frac > 0).any())))
        S = pd.DataFrame(rows)
        # derivative on the bias grid (sorted by bias; averages any duplicated bias)
        sb = S.groupby("bias")[["I_core", "I_bg"]].mean().sort_index()
        w = cfg.savgol_window if len(sb) >= cfg.savgol_window else (len(sb) - 1) // 2 * 2 + 1
        dv = np.median(np.diff(sb.index.values))
        for c in ("I_core", "I_bg"):
            y = sb[c].values.astype(float)
            ok = np.isfinite(y)
            if ok.sum() < max(3, w):
                der = np.full(len(y), np.nan)
            else:
                yf = np.interp(sb.index.values, sb.index.values[ok], y[ok])   # bridge gaps (defect outside field)
                der = savgol_filter(yf, w, cfg.savgol_order, deriv=1, delta=dv) if w > cfg.savgol_order else np.gradient(yf, dv)
                der[~ok] = np.nan
            S["dIdV_" + c.split("_")[1]] = S.bias.map(dict(zip(sb.index, der)))
        S["distinguishable"] = np.abs(S.z) >= cfg.z_distinct
        S["both_scans_agree"] = (np.sign(S.z_scan1) == np.sign(S.z_scan2)) & (np.abs(S.z_scan1) >= 2) & (np.abs(S.z_scan2) >= 2)
        S["track_reliable"] = S.frac_tracked >= 0.5
        S["surface_low_conduction"] = np.abs(S.I_bg) < cfg.gap_threshold_A
        # polarity: does the defect carry MORE (enhanced) or LESS (suppressed) current than the surface in the
        # bias-driven direction? (positive sample bias -> positive current in this instrument's convention)
        S["polarity"] = np.where(S.bias == 0, "none", np.where(S.dI * np.sign(S.bias) > 0, "enhanced", "suppressed"))
        # defect-specific response inside the window where the pristine surface barely conducts,
        # reproduced in both repeat scans -> bias range consistent with a possible in-gap state
        S["in_gap_candidate"] = S.surface_low_conduction & S.distinguishable & S.both_scans_agree & (S.bias != 0)
        out.append(S)
    return pd.concat(out, ignore_index=True)


def contiguous_ranges(bias, flag, step=0.1):
    """Group flagged biases into contiguous ranges [(lo, hi), ...]."""
    b = np.sort(np.round(np.asarray(bias)[np.asarray(flag, bool)], 3))
    if len(b) == 0:
        return []
    out, lo, prev = [], b[0], b[0]
    for x in b[1:]:
        if x - prev > 1.5 * step:
            out.append((lo, prev))
            lo = x
        prev = x
    out.append((lo, prev))
    return out


# ----------------------------------------------------------------------------- driver
def run_dataset(folder, cfg: Config | None = None, offset_bias_V=0.0):
    """Full pipeline for one folder. Returns a dict of DataFrames/arrays (see keys)."""
    cfg = cfg or Config()
    meta, stacks = load_series(folder, channels=tuple(dict.fromkeys([cfg.current_channel, cfg.lattice_channel])))
    px = meta.px_nm.iloc[0]
    cur = stacks[cfg.current_channel]
    FM = np.array([feature_map(c, px, cfg) for c in cur])
    drift = estimate_drift(meta, stacks, FM, cfg)
    d = drift["d"]
    groups = bias_groups(meta.bias.values)
    Al, valid = apply_shift(FM, d, border_px=np.ceil(max(3, cfg.border_nm / px)))
    Z, noise = significance_maps(Al, valid, groups)
    S = anomaly_score(Z)
    defects, Sz = detect_defects(S, Z, px, cfg)
    tracks = track_defects(FM, d, defects, cfg)
    # instrument offset: median current over the 0 V frames (true current must vanish there)
    z0 = np.isclose(meta.bias.values, offset_bias_V, atol=1e-3)
    offset = float(np.median(cur[z0])) if z0.any() else 0.0
    if len(defects):
        frames = extract_iv(cur, meta, defects, tracks, cfg, offset_A=offset)
        summary = summarize_iv(frames, cfg)
    else:
        frames, summary = pd.DataFrame(), pd.DataFrame()
    return dict(cfg=cfg, meta=meta, px_nm=px, drift=drift, groups=groups, Z=Z, S=S, Sz=Sz, defects=defects,
                tracks=tracks, frames=frames, summary=summary, offset_A=offset, FM=FM)
