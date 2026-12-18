"""
cafm_ml.py - unsupervised machine-learning framework for bias-dependent SPM image series
(conductive AFM here; any series of current / signal maps recorded at a sequence of biases).

No defect positions, defect counts, defect sizes, characteristic biases, band edges or material
parameters are supplied: all of them are learned from the data. The only inputs are the image stack,
the bias of each frame, the pixel size and (optionally) frame times, a topography channel and an
atomically resolved channel. Data enter as a Series: load_ibw_series(folder) for Asylum .ibw files
(channels and the bias key are found automatically), or series_from_arrays(...) for anything else.

Learning components (all unsupervised / self-supervised):
  1. Drift           Gaussian-process posterior over the drift trajectory d(t) (RBF + linear trend +
                     Brownian-motion kernel), conditioned on pairwise registration measurements
                     (atomic-lattice phases when a lattice is resolved, otherwise sign-agnostic
                     cross-correlation). Hyper-parameters and the measurement-noise scale maximise the
                     marginal likelihood. The reported sd adds the disagreement between the GP and a robust
                     least-squares chain of the same measurements (model uncertainty). Drift-corrected
                     current and topography stacks can be exported (aligned_stack).
  2. Discovery       Every pixel is described by its bias spectrum (drift-aligned, repeat-normalised
                     current contrast). A robust covariance model (Minimum Covariance Determinant) learns
                     the pristine surface; pixels beyond the chi-square quantile at a family-wise alpha in
                     BOTH repeat sweeps are anomalous; DBSCAN groups them into defect instances. If > 20 %
                     of the scan is flagged (one defect filling a small scan) a GMM segmentation of all
                     pixels is used instead and localised, strong classes are kept.
  3. Spectral types  GMM (BIC) on the defect pixels' spectral shapes -> defect sub-structure.
  4. Tracking        Per defect, matched-filter relocations smoothed by a GP over time; the drift +
                     offset posterior sd says, frame by frame, whether the position is reliable
                     (sd < half the learned core radius) - also at biases where the defect is invisible.
  5. Distinguish-    At every bias, a shrinkage-LDA classifier on 3x3 patches is trained on one repeat
     ability         scan (core vs same-scan-line surroundings) and tested on the other; the held-out
                     separation d' (and AUC) is compared with the same pipeline at pseudo-defect sites
                     -> z_AUC (z of d'; d' does not saturate on textured surfaces as the AUC does).
  6. I-V, dI/dV      Core and surroundings currents with repeat-scan SEM; excess current dI with a local
                     repeat-noise z-score; Savitzky-Golay dI/dV (non-uniform bias grids allowed); excess
                     conductance dG; conduction onsets of core and surroundings on each bias branch.
  7. Gap window      Per bias branch, the surroundings' log-current is split into a low and a high class
                     (exact 1-D two-class optimum); the contiguous low run around 0 V is the gap window.
                     Conducting points whose log-current is flat are flagged as a current plateau.
  8. Mid-gap states  = bias points inside the gap window (not 0 V) where the defect is distinguishable,
                     located reliably and carries a significant excess (enhanced) or deficit
                     (suppressed) current. Cross-sweep consensus when the same area is measured twice.
  9. Classification  Per-defect descriptors from topography (drift-averaged height and lattice-channel
                     contrast vs random surface sites, radial profile), I-V (normalised contrast curve,
                     onset shifts), dI/dV (log conductance ratio), the z_AUC profile and the footprint
                     shape; block-weighted standardisation, PCA, Ward clustering, k by silhouette.

Depends on cafm_defects.py (I/O, destriping, registration measurements, ROI statistics).
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.signal import savgol_filter
from scipy.stats import chi2

import cafm_defects as cd


@dataclass
class MLConfig:
    base: cd.Config = None
    alpha_pixel: float = 0.01        # family-wise false-alarm rate over all pixels (Bonferroni)
    mcd_fit_px: int = 6000           # pixels sampled to fit the robust covariance
    dbscan_eps_px: float = 1.5       # 8-connectivity
    dbscan_min_samples: int = 3
    gmm_kmax: int = 6
    n_null_sites: int = 30           # pseudo-defects per bias for the AUC null
    cv_folds: int = 5
    z_auc: float = 3.0               # distinguishable if z_AUC >= this (both scans)
    max_class_px: int = 1500         # per class, per frame, for the classifier
    savgol_window: int = 5
    seed: int = 0

    def __post_init__(self):
        if self.base is None:
            self.base = cd.Config()


# ----------------------------------------------------------------------------- generic data layer
@dataclass
class Series:
    """A bias-dependent SPM image series in a format-independent form.
    current : (N, H, W) current maps in A; rows = slow-scan lines, columns = fast axis (display origin='lower')
    bias    : (N,) SAMPLE bias of each frame in V (any order, any spacing, any number of repeats per bias)
    px_nm   : pixel size in nm
    t_s     : (N,) acquisition time in s (default: frame index, i.e. equally spaced)
    channels: optional extra (N, H, W) maps, e.g. 'topography' (m), 'lattice' (any atomically resolved channel)
    meta    : optional per-frame table (file names, scan direction, stage offsets, ...)"""
    current: np.ndarray
    bias: np.ndarray
    px_nm: float
    t_s: np.ndarray = None
    channels: dict = field(default_factory=dict)
    meta: pd.DataFrame = None
    name: str = ""

    def __post_init__(self):
        self.current = np.asarray(self.current, dtype=np.float32)
        N = len(self.current)
        self.bias = np.asarray(self.bias, dtype=float)
        if self.t_s is None:
            self.t_s = np.arange(N, dtype=float)
        self.t_s = np.asarray(self.t_s, dtype=float)
        m = pd.DataFrame(index=range(N)) if self.meta is None else self.meta.reset_index(drop=True).copy()
        m["frame"] = np.arange(N)
        if "file" not in m:
            m["file"] = [f"frame{k:04d}" for k in range(N)]
        m["bias"] = self.bias
        m["t_s"] = self.t_s - self.t_s.min()
        m["px_nm"] = float(self.px_nm)
        m["n_px"] = self.current.shape[2]
        if "scan_down" not in m:
            m["scan_down"] = np.nan
        self.meta = m


def _pick_label(labels, wanted, prefer=(), avoid=()):
    if wanted not in (None, "auto"):
        if wanted not in labels:
            raise KeyError(f"channel {wanted!r} not in {labels}")
        return wanted
    for p in prefer:
        for lab in labels:
            ll = lab.lower()
            if p in ll and not any(a in ll for a in avoid):
                return lab
    return None


def load_ibw_series(folder, current="auto", topography="auto", lattice="auto"):
    """Asylum Research / Igor .ibw series -> Series. Channels are found by name (auto) or given explicitly;
    the sample bias is SurfaceVoltage - TipVoltage (whichever of the two the instrument drives)."""
    import datetime
    import glob
    import re
    files = sorted(glob.glob(os.path.join(folder, "*.ibw")), key=lambda f: int(re.search(r"(\d+)\.ibw$", f).group(1)))
    if not files:
        raise FileNotFoundError(f"no .ibw files in {folder}")
    labels = list(cd.load_ibw(files[0])["images"])
    lc = _pick_label(labels, current, prefer=("currenttrace", "current"), avoid=("retrace",))
    lt = _pick_label(labels, topography, prefer=("heighttrace", "height", "zsensortrace", "zsensor"), avoid=("retrace",))
    ll = _pick_label(labels, lattice, prefer=("deflectiontrace", "deflection", "lateraltrace", "lateral"), avoid=("retrace",)) or lt
    if lc is None:
        raise KeyError(f"no current channel among {labels}")
    cur, topo, lat, rows = [], [], [], []
    for i, f in enumerate(files):
        r = cd.load_ibw(f)
        n = r["note"]
        sv, tv = cd._f(n, "SurfaceVoltage"), cd._f(n, "TipVoltage")
        if np.isfinite(sv) or np.isfinite(tv):
            bias = (sv if np.isfinite(sv) else 0.0) - (tv if np.isfinite(tv) else 0.0)
        else:
            bias = cd._f(n, "Bias")
        try:
            t = datetime.datetime.strptime(n["Date"] + " " + n["Time"], "%Y-%m-%d %I:%M:%S %p").timestamp()
        except (KeyError, ValueError):
            t = np.nan
        cur.append(r["images"][lc])
        if lt:
            topo.append(r["images"][lt])
        if ll:
            lat.append(r["images"][ll])
        rows.append(dict(file=os.path.basename(f), bias=bias, t=t, scan_size_m=cd._f(n, "ScanSize"),
                         scan_down=cd._f(n, "ScanDown"), x_offset_m=cd._f(n, "XOffset"), y_offset_m=cd._f(n, "YOffset")))
    meta = pd.DataFrame(rows)
    n_px = cur[0].shape[1]
    if meta.scan_size_m.nunique() != 1:
        raise ValueError("scan size changes within the series; split it first")
    t = meta.t.values
    if not np.isfinite(t).all():
        t = np.arange(len(meta), dtype=float)
    ch = {}
    if topo:
        ch["topography"] = np.array(topo)
    if lat:
        ch["lattice"] = np.array(lat)
    S = Series(current=np.array(cur), bias=meta.bias.values, px_nm=meta.scan_size_m.iloc[0] * 1e9 / n_px, t_s=t,
               channels=ch, meta=meta.drop(columns=["t"]), name=os.path.basename(os.path.normpath(folder)))
    S.meta.attrs["channels_used"] = dict(current=lc, topography=lt, lattice=ll)
    return S


def series_from_arrays(current, bias, px_nm, t_s=None, topography=None, lattice=None, name="series", meta=None):
    """Any other bias-dependent SPM data (STM/STS maps, KPFM, other cAFM vendors): pass arrays directly."""
    ch = {}
    if topography is not None:
        ch["topography"] = np.asarray(topography)
    if lattice is not None:
        ch["lattice"] = np.asarray(lattice)
    return Series(current=current, bias=bias, px_nm=px_nm, t_s=t_s, channels=ch, meta=meta, name=name)


def aligned_stack(stack, d_mean, level=True):
    """Drift-corrected copy of a stack in frame-0 coordinates (+ validity mask). With level=True each frame
    is plane- and line-levelled first (for topography-type channels)."""
    st = np.asarray(stack, dtype=np.float64)
    if level:
        st = np.array([cd.plane_level(s) for s in st])
        st = st - np.median(st, axis=2, keepdims=True)
    Al, valid = cd.apply_shift(st, d_mean, border_px=2)
    return np.where(valid, Al, np.nan).astype(np.float32), valid


# ----------------------------------------------------------------------------- features
def feature_map(img, px_nm, n_px, cfg: cd.Config):
    """Destriped, plane-levelled, low-passed current map in noise units. The high-pass is applied only
    when the scan is >= 5x its scale (otherwise only the mean is removed: a small scan cannot support it)."""
    im, ratio = cd.destripe(img, cfg.noise_floor_A)
    if ratio:
        im = im / np.median(im) - 1
    im = cd.plane_level(im)
    # residual slow line-to-line (time-domain) drifts that span more lines than the destriping window:
    # robust per-line median removal (assumes a defect covers less than half of a scan line)
    im = im - np.median(im, axis=1, keepdims=True)
    hf = im - ndi.gaussian_filter(im, 1.0)
    im = np.clip(im / (np.median(np.abs(hf)) * 1.4826 * 2 + 1e-30), -50, 50)
    lp = ndi.gaussian_filter(im, cfg.lp_nm / px_nm)
    if n_px * px_nm >= 5 * cfg.hp_nm:
        return lp - ndi.gaussian_filter(im, cfg.hp_nm / px_nm, mode="reflect")
    return lp - lp.mean()


# ----------------------------------------------------------------------------- 1. GP drift
def drift_measurements(meta, lat_stack, FM, cfg: cd.Config):
    px = meta.px_nm.iloc[0]
    if cfg.use_lattice and lat_stack is not None:
        peaks = cd.detect_lattice(lat_stack.astype(float), cfg)
        if len(peaks) >= 2:
            meas, qc = cd.lattice_measurements(lat_stack.astype(float), peaks, cfg)
            if meas:
                return meas, "atomic-lattice phase", qc
    maxshift = max(3, int(round(cfg.max_step_nm / px)))
    meas, table, feat, nul = cd.current_pair_measurements(FM, maxshift, cfg)
    return meas, "current cross-correlation", dict(n_tested=len(table), null_mean=float(nul[0]), null_sd=float(nul[1]))


def _kern(t, a, l, b, w=0.0):
    """RBF (smooth wander) + linear trend + Brownian motion (accumulating drift, zero at the first frame)."""
    dt = t[:, None] - t[None, :]
    tc = t - t.mean()
    t0 = t - t.min()
    return (a ** 2 * np.exp(-0.5 * dt ** 2 / l ** 2) + b ** 2 * np.outer(tc, tc)
            + w ** 2 * np.minimum(t0[:, None], t0[None, :]))


def gp_drift(t_min, meas, N, robust_w=None, min_length_min=2.0):
    """GP posterior of d(t) (px) per axis from pairwise differences d_j - d_i (+ gauge d_0 = 0).
    The RBF length scale is learned but bounded below by min_length_min (about 7 frames): thermal/piezo
    drift is smooth over minutes, so faster frame-to-frame scatter is treated as measurement noise."""
    M = len(meas)
    A = np.zeros((M + 1, N))
    y = np.zeros((M + 1, 2))
    sig = np.zeros(M + 1)
    for q, m in enumerate(meas):
        A[q, m[1]] += 1
        A[q, m[0]] -= 1
        y[q] = m[2], m[3]
        sig[q] = m[4] / np.sqrt(max(robust_w[q], 1e-3)) if robust_w is not None else m[4]
    A[M, 0] = 1
    sig[M] = 1e-3
    mean, std, params = np.zeros((N, 2)), np.zeros((N, 2)), []
    for c in range(2):
        def nll(th):
            a, l, b, s, w = np.exp(th)
            K = _kern(t_min, a, l, b, w) + 1e-8 * np.eye(N)
            Sd = sig.copy()
            Sd[:M] *= s
            S = A @ K @ A.T + np.diag(Sd ** 2)
            try:
                cf = cho_factor(S, lower=True)
            except np.linalg.LinAlgError:
                return 1e12
            return 0.5 * y[:, c] @ cho_solve(cf, y[:, c]) + np.log(np.diag(cf[0])).sum()
        best = None
        for l0 in (3.0, 10.0, 30.0):
            for w0 in (0.01, 0.5):
                r = minimize(nll, np.log([np.std(y[:M, c]) + 0.1, l0, 0.1, 1.0, w0]), method="L-BFGS-B",
                             bounds=[(-7, 5), (np.log(min_length_min), np.log(200)), (-9, 4), (-5, 4), (-9, 3)])
                if best is None or r.fun < best.fun:
                    best = r
        a, l, b, s, w = np.exp(best.x)
        K = _kern(t_min, a, l, b, w) + 1e-8 * np.eye(N)
        Sd = sig.copy()
        Sd[:M] *= s
        cf = cho_factor(A @ K @ A.T + np.diag(Sd ** 2), lower=True)
        KA = K @ A.T
        mean[:, c] = KA @ cho_solve(cf, y[:, c])
        std[:, c] = np.sqrt(np.clip(np.diag(K - KA @ cho_solve(cf, KA.T)), 0, None))
        params.append(dict(rbf_amp_px=float(a), length_min=float(l), trend_px_per_min=float(b), noise_scale=float(s),
                           brownian_px_per_sqrt_min=float(w)))
    return mean, std, params


# ----------------------------------------------------------------------------- 2. discovery
def repeat_cubes(FM, d, bias, px, cfg: cd.Config, row_smooth=3):
    """Two drift-aligned cubes (first / last scan at each bias), each divided by a ROW-WISE robust
    noise from the repeat difference (time-localised artefacts that do not repeat are down-weighted).
    Returned bias-sorted, shape (G, H, W)."""
    groups = cd.bias_groups(bias)
    Al, valid = cd.apply_shift(FM, d, border_px=np.ceil(max(3, cfg.border_nm / px)))
    G, (H, W) = len(groups), Al.shape[1:]
    C1 = np.full((G, H, W), np.nan)
    C2 = np.full((G, H, W), np.nan)
    for q, (_, ks) in enumerate(groups):
        k1, k2 = ks[0], ks[-1]
        vv = valid[k1] & valid[k2]
        if k1 == k2:
            r0 = Al[k1] - ndi.gaussian_filter(Al[k1], 2)
            sig_row = np.full(H, np.median(np.abs(r0[vv])) * 1.4826 * 1.5)
        else:
            diff = np.where(vv, Al[k1] - Al[k2], np.nan)
            glob = np.nanmedian(np.abs(diff - np.nanmedian(diff))) * 1.4826 / np.sqrt(2)
            ok_rows = np.isfinite(diff).sum(1) > 10
            r = np.full(H, glob)
            dr = diff[ok_rows]
            r[ok_rows] = np.nanmedian(np.abs(dr - np.nanmedian(dr, axis=1, keepdims=True)), axis=1) * 1.4826 / np.sqrt(2)
            sig_row = np.maximum(ndi.maximum_filter1d(r, 2 * row_smooth + 1), glob)
        C1[q] = np.where(vv, Al[k1] / sig_row[:, None], np.nan)
        C2[q] = np.where(vv, Al[k2] / sig_row[:, None], np.nan)
    order = np.argsort([g[0] for g in groups])
    return C1[order], C2[order], np.array([groups[i][0] for i in order]), groups, Al, valid


def mcd_distance(C, n_fit, seed):
    from sklearn.covariance import MinCovDet
    G, H, W = C.shape
    X = C.reshape(G, -1).T
    nval = np.isfinite(X).sum(1)
    use = nval >= 0.5 * G
    Xf = np.nan_to_num(X)
    full = np.flatnonzero(nval == G)
    rng = np.random.default_rng(seed)
    idx = rng.choice(full, min(n_fit, len(full)), replace=False)
    mcd = MinCovDet(random_state=seed).fit(Xf[idx])
    d2 = mcd.mahalanobis(Xf)
    d2[~use] = np.nan
    return d2.reshape(H, W), use.reshape(H, W)


def _dbscan_instances(mask, px, mcfg):
    from sklearn.cluster import DBSCAN
    yy, xx = np.nonzero(mask)
    inst = np.full(mask.shape, -1)
    if len(yy):
        lab = DBSCAN(eps=mcfg.dbscan_eps_px, min_samples=mcfg.dbscan_min_samples).fit_predict(np.c_[yy, xx])
        min_area = max(9, np.pi * (2 * mcfg.base.lp_nm / px) ** 2)     # cannot resolve anything smaller than the low-pass PSF
        sizes = pd.Series(lab[lab >= 0]).value_counts()
        for i, c in enumerate(sizes[sizes >= min_area].index):
            inst[yy[lab == c], xx[lab == c]] = i
    return inst


def _segment(C1, C2, mcfg):
    """GMM (BIC) segmentation of ALL pixels by their bias spectra (PCA, 90 % variance)."""
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    G, H, W = C1.shape
    region = np.isfinite(C1).sum(0) >= 0.5 * G
    X = np.clip(np.nan_to_num(0.5 * (C1 + C2)).reshape(G, -1).T[region.ravel()], -30, 30)
    pca = PCA(n_components=min(8, G), random_state=mcfg.seed).fit(X)
    k = int(min(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.9) + 1, pca.n_components_))
    P = pca.transform(X)[:, :k]
    rng = np.random.default_rng(mcfg.seed)
    idx = rng.choice(len(P), min(6000, len(P)), replace=False)
    fits = [GaussianMixture(n, covariance_type="full", random_state=mcfg.seed, n_init=2).fit(P[idx]) for n in range(1, mcfg.gmm_kmax + 1)]
    gm = fits[int(np.argmin([f.bic(P[idx]) for f in fits]))]
    lab = np.full(H * W, -1)
    lab[region.ravel()] = gm.predict(P)
    lab = lab.reshape(H, W)
    norm = np.full((H, W), np.nan)
    norm[region] = np.linalg.norm(X, axis=1)
    dist = ndi.distance_transform_edt(region)
    border = region & (dist <= max(2, 0.05 * H))
    info = []
    for c in range(gm.n_components):
        m = lab == c
        info.append(dict(cls=c, n=int(m.sum()), border_touch=float((m & border).sum() / max(m.sum(), 1)),
                         mean_norm=float(np.nanmean(norm[m]))))
    return lab, norm, pd.DataFrame(info), region


def discover(C1, C2, px, mcfg: MLConfig, max_anomalous_frac=0.2):
    """Two learned modes, chosen from the data:
    'anomaly'      robust covariance (MCD) of the surface, chi2 threshold at family-wise alpha in BOTH repeat
                   sweeps, DBSCAN instances. Valid when the pristine surface is the majority of the scan.
    'segmentation' used when the anomaly model flags more than max_anomalous_frac of the scan (the 'surface'
                   majority assumption fails, e.g. one defect filling a 10 nm scan): GMM segmentation of all
                   pixels by bias spectrum; classes that are both more localised (border contact below the
                   median class) and stronger (spectral norm above the median class) than the typical class
                   are objects (defects); the rest are extended surface/background.
    In both modes the core of each defect is learned (strongest half by anomaly, or strongest class)."""
    d2a, use = mcd_distance(C1, mcfg.mcd_fit_px, mcfg.seed)
    d2b, _ = mcd_distance(C2, mcfg.mcd_fit_px, mcfg.seed + 1)
    d2 = np.fmin(d2a, d2b)
    G = C1.shape[0]
    thr = chi2.isf(mcfg.alpha_pixel / use.sum(), G)
    an = np.nan_to_num(d2) > thr
    calib = float(np.nanmedian(d2a[use & ~an]) / chi2.median(G))
    frac = float(an.sum() / use.sum())
    if frac <= max_anomalous_frac:
        inst = _dbscan_instances(an, px, mcfg)
        core = np.zeros(inst.shape, bool)
        for i in range(inst.max() + 1):
            f = inst == i
            core |= f & (d2 >= np.median(d2[f]))
        return dict(mode="anomaly (robust covariance)", score=d2, thr=float(thr), anomalous=an, inst=inst, core=core,
                    chi2_calibration=calib, anomalous_frac=frac)
    lab, norm, info, region = _segment(C1, C2, mcfg)
    obj = info[(info.border_touch < info.border_touch.median()) & (info.mean_norm > info.mean_norm.median())].cls.values
    if len(obj) == 0:
        obj = np.array([info.cls.values[int(np.argmax(info.mean_norm * (1 - info.border_touch)))]])
    objmask = np.isin(lab, obj)
    inst = _dbscan_instances(objmask, px, mcfg)
    core = np.zeros(inst.shape, bool)
    for i in range(inst.max() + 1):
        f = inst == i
        cl = [c for c in obj if (f & (lab == c)).any()]
        best = max(cl, key=lambda c: info.set_index("cls").loc[c, "mean_norm"])
        core |= f & (lab == best)
    return dict(mode="segmentation (GMM on all pixels)", score=norm, thr=0.0, anomalous=objmask, inst=inst, core=core,
                chi2_calibration=calib, anomalous_frac=frac, seg_labels=lab, seg_info=info)


def spectral_classes(C1, C2, inst, mcfg: MLConfig):
    """GMM (BIC) on amplitude-normalised bias spectra of all defect pixels -> spectral classes."""
    from sklearn.decomposition import PCA
    from sklearn.mixture import GaussianMixture
    mask = inst >= 0
    cls = np.full(inst.shape, -1)
    if mask.sum() < 20:
        return cls, None, np.zeros((0, C1.shape[0])), []
    X = np.clip(np.nan_to_num(0.5 * (C1[:, mask] + C2[:, mask]).T), -30, 30)
    Xs = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    pca = PCA(n_components=min(8, X.shape[1], len(X) - 1), random_state=mcfg.seed).fit(Xs)
    k = int(min(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.9) + 1, pca.n_components_))
    P = pca.transform(Xs)[:, :k]
    rng = np.random.default_rng(mcfg.seed)
    idx = rng.choice(len(P), min(5000, len(P)), replace=False)
    fits = [GaussianMixture(n, covariance_type="full", random_state=mcfg.seed, n_init=2).fit(P[idx])
            for n in range(1, mcfg.gmm_kmax + 1) if n <= len(idx) // 10]
    bic = [f.bic(P[idx]) for f in fits]
    gm = fits[int(np.argmin(bic))]
    lab = gm.predict(P)
    # order classes by mean anomaly amplitude (class 0 = strongest)
    amp = np.array([np.linalg.norm(X[lab == j], axis=1).mean() if (lab == j).any() else 0 for j in range(gm.n_components)])
    order = np.argsort(-amp)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    lab = remap[lab]
    cls[mask] = lab
    spectra = np.array([X[lab == j].mean(0) for j in range(gm.n_components)])
    return cls, gm, spectra, bic


def defect_table(disc, cls, px):
    """Position = centroid of the learned core; size from the core's second moments; footprint radius
    from the whole instance."""
    sc, inst, core = disc["score"], disc["inst"], disc["core"]
    rows = []
    n_cls = int(cls.max()) + 1 if (cls >= 0).any() else 0
    order = sorted(range(inst.max() + 1), key=lambda i: -np.nanmax(sc[inst == i]))   # D1 = strongest
    for rank, i in enumerate(order):
        yy, xx = np.nonzero(core & (inst == i))
        cy, cx = yy.mean(), xx.mean()
        s = np.sqrt(0.5 * (yy.var() + xx.var())) if len(yy) > 1 else 1.0
        ev = np.sort(np.linalg.eigvalsh(np.cov(np.c_[yy, xx].T))) if len(yy) > 2 else np.array([1.0, 1.0])
        fy, fx = np.nonzero(inst == i)
        frac = np.bincount(cls[fy, fx][cls[fy, fx] >= 0], minlength=n_cls) / len(fy)
        rows.append(dict(defect=f"D{rank + 1}", inst_id=i, y=cy, x=cx, sigma_px=max(s, 1.0), area_px=len(fy), core_px=len(yy),
                         y_nm=cy * px, x_nm=cx * px, sigma_nm=max(s, 1.0) * px, r_eq_nm=np.sqrt(len(fy) / np.pi) * px,
                         r_core_nm=np.sqrt(len(yy) / np.pi) * px,
                         ellipticity=float(1 - np.sqrt(max(ev[0], 1e-9) / ev[1])), peak_score=float(np.nanmax(sc[fy, fx])),
                         **{f"class{j}_frac": float(frac[j]) for j in range(n_cls)}))
    return pd.DataFrame(rows)


def learned_masks(disc, defects):
    """core = learned core of each defect (discover); surroundings = band just outside the whole footprint
    and off every defect (width max(3 px, half the core radius)). Offsets relative to the core centre."""
    inst, an = disc["inst"], disc["anomalous"]
    H, W = inst.shape
    any_def = ndi.binary_dilation(inst >= 0, iterations=2) | an
    masks = {}
    for _, D in defects.iterrows():
        foot = inst == D.inst_id
        core = foot & disc["core"]
        width = max(3, int(round(0.5 * np.sqrt(core.sum() / np.pi))))
        dist = ndi.distance_transform_edt(~foot)
        ring = (dist > 1) & (dist <= 1 + width) & ~any_def
        cy, cx = int(round(D.y)), int(round(D.x))
        cyy, cxx = np.nonzero(core)
        ryy, rxx = np.nonzero(ring)
        same = np.isin(ryy, np.unique(cyy))           # surroundings on the core's own scan lines
        if same.sum() < 10:
            same[:] = True
        masks[D.defect] = dict(core=(cyy - cy, cxx - cx), ring=(ryy - cy, rxx - cx),
                               ring_same_lines=(ryy[same] - cy, rxx[same] - cx),
                               r_core_px=float(np.sqrt(core.sum() / np.pi)), ring_width_px=width)
    return masks


# ----------------------------------------------------------------------------- 4. tracking
def gp_tracks(FM, d_mean, d_std, t_min, defects, masks, cfg: cd.Config):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
    if len(defects) == 0:
        return pd.DataFrame()
    tr = cd.track_defects(FM, d_mean, defects[["defect", "y", "x", "sigma_px"]], cfg)
    out = []
    for name, g in tr.groupby("defect", sort=False):
        g = g.sort_values("frame").copy()
        D = defects.set_index("defect").loc[name]
        rc = masks[name]["r_core_px"]
        ok = g.tracked.values
        mu, sd = np.zeros((len(g), 2)), np.zeros((len(g), 2))
        for c, col in enumerate(("oy", "ox")):
            if ok.sum() >= 3:
                k = C(1.0, (1e-3, 1e3)) * RBF(5.0, (0.5, 100)) + WhiteKernel(0.1, (1e-4, 1e2))
                gp = GaussianProcessRegressor(k, normalize_y=True, random_state=0).fit(t_min[g.frame.values[ok], None], g[col].values[ok])
                mu[:, c], sd[:, c] = gp.predict(t_min[g.frame.values, None], return_std=True)
            # else: never re-located directly -> position from the drift posterior alone (flagged below)
        fr = g.frame.values
        g["off_y"], g["off_x"] = mu[:, 0], mu[:, 1]
        g["y_px"] = D.y + d_mean[fr, 0] + mu[:, 0]
        g["x_px"] = D.x + d_mean[fr, 1] + mu[:, 1]
        g["pos_std_px"] = np.sqrt(d_std[fr, 0] ** 2 + d_std[fr, 1] ** 2 + sd[:, 0] ** 2 + sd[:, 1] ** 2)
        g["position_reliable"] = g.pos_std_px < 0.5 * max(rc, 2.0)
        g["n_frames_relocated"] = int(ok.sum())
        out.append(g)
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------- 5. distinguishability
def _patch_features(F, yy, xx):
    H, W = F.shape
    feats = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            feats.append(F[np.clip(yy + dy, 0, H - 1), np.clip(xx + dx, 0, W - 1)])
    return np.stack(feats, 1)


def _sample(F, cy, cx, core, ring, rng, mcfg, excl=None):
    """features/labels of core (1) and same-scan-line surroundings (0) pixels placed at (cy, cx)."""
    H, W = F.shape
    iy, ix = int(round(cy)), int(round(cx))

    def place(off, use_excl):
        y, x = off[0] + iy, off[1] + ix
        ok = (y >= 0) & (y < H) & (x >= 0) & (x < W)
        y, x = y[ok], x[ok]
        if use_excl and excl is not None:
            k = ~excl[y, x]
            y, x = y[k], x[k]
        return y, x
    y1, x1 = place(core, False)
    y0, x0 = place(ring, True)
    if len(y1) < 10 or len(y0) < 10:
        return None
    if len(y1) > mcfg.max_class_px:
        s = rng.choice(len(y1), mcfg.max_class_px, replace=False); y1, x1 = y1[s], x1[s]
    if len(y0) > mcfg.max_class_px:
        s = rng.choice(len(y0), mcfg.max_class_px, replace=False); y0, x0 = y0[s], x0[s]
    X = np.r_[_patch_features(F, y1, x1), _patch_features(F, y0, x0)]
    y = np.r_[np.ones(len(y1)), np.zeros(len(y0))]
    return X, y, np.r_[y1, y0]


def _dprime(score, y):
    a, b = score[y == 1], score[y == 0]
    return float((a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var()) + 1e-12))


def _xscan_auc(samples, block):
    """Train a linear classifier (shrinkage LDA) on one repeat scan and test it on the other (both ways):
    a defect signature counts only if it transfers between independent scans. Returns the held-out AUC and
    the held-out separation d' (difference of mean decision scores / pooled sd), which, unlike the AUC,
    does not saturate when core and surroundings separate completely. With a single scan, fall back to
    scan-line-blocked cross-validation within it."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    ok = [s for s in samples if s is not None and len(np.unique(s[1])) == 2]
    if len(ok) >= 2:
        aucs, dps = [], []
        for a, b in ((ok[0], ok[1]), (ok[1], ok[0])):
            m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(a[0], a[1])
            sc = m.decision_function(b[0])
            aucs.append(roc_auc_score(b[1], sc))
            dps.append(_dprime(sc, b[1]))
        return float(np.mean(aucs)), float(np.mean(dps)), "cross-scan"
    if len(ok) == 1:
        X, y, rows = ok[0]
        grp = rows // block
        n = min(5, len(np.unique(grp)))
        if n < 2:
            return np.nan, np.nan, "none"
        sc = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=n).split(X, y, grp):
            if len(np.unique(y[tr])) < 2:
                return np.nan, np.nan, "none"
            sc[te] = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(X[tr], y[tr]).decision_function(X[te])
        return float(roc_auc_score(y, sc)), _dprime(sc, y), "within-scan CV"
    return np.nan, np.nan, "none"


def distinguishability(FM, d_mean, tracks, defects, masks, inst_raw, groups, px, mcfg: MLConfig):
    """Per defect and bias: cross-scan AUC (core vs same-line surroundings) and its z against the same
    pipeline at pseudo-defect sites (same physical spot in both scans, off every defect)."""
    rng = np.random.default_rng(mcfg.seed)
    N, H, W = FM.shape
    block = int(max(4, np.ceil(2 * mcfg.base.lp_nm / px)))
    any_raw = inst_raw
    rows = []
    for _, D in defects.iterrows():
        mk = masks[D.defect]
        core, ring = mk["core"], mk["ring_same_lines"]
        cmax = int(np.ceil(np.abs(np.r_[core[0], core[1]]).max())) + 1
        T = tracks[tracks.defect == D.defect].set_index("frame")
        for b, ks in groups:
            samp = [_sample(FM[k], T.loc[k, "y_px"], T.loc[k, "x_px"], core, ring, rng, mcfg, any_raw[k]) for k in ks]
            auc, dp, mode = _xscan_auc(samp, block)
            # pseudo-defects: a frame-0 position c whose core stays inside, and off all defects, in every scan
            okc = np.ones((H, W), bool)
            for k in ks:
                o = ~ndi.binary_dilation(any_raw[k], iterations=cmax)
                o[:cmax, :] = o[-cmax:, :] = o[:, :cmax] = o[:, -cmax:] = False
                okc &= ndi.shift(o.astype(float), -d_mean[k], order=0, mode="constant", cval=0) > 0.5
            cand = np.flatnonzero(okc)
            nulls = []
            if len(cand) >= 5:
                src = "pseudo-defects"
                for p in rng.choice(cand, size=min(mcfg.n_null_sites, len(cand)), replace=False):
                    py, pxx = p // W, p % W
                    sn = [_sample(FM[k], py + d_mean[k, 0], pxx + d_mean[k, 1], core, ring, rng, mcfg, any_raw[k]) for k in ks]
                    a, dpn, _ = _xscan_auc(sn, block)
                    if np.isfinite(a):
                        nulls.append((a, dpn))
            else:
                # no room for pseudo-defects (one defect fills the scan): toroidal-shift null. Both scans are
                # circularly shifted by the same random offset (>= 2 core radii), which keeps their spatial
                # statistics and their mutual registration but breaks the link to the defect.
                src = "toroidal shifts"
                rmin = 2 * mk["r_core_px"]
                tries = 0
                while len(nulls) < mcfg.n_null_sites and tries < 5 * mcfg.n_null_sites:
                    tries += 1
                    sy, sx = rng.integers(0, H), rng.integers(0, W)
                    if min(sy, H - sy) ** 2 + min(sx, W - sx) ** 2 < rmin ** 2:
                        continue
                    sn = [_sample(np.roll(FM[k], (sy, sx), axis=(0, 1)), T.loc[k, "y_px"], T.loc[k, "x_px"], core, ring, rng, mcfg,
                                  np.roll(any_raw[k], (sy, sx), axis=(0, 1))) for k in ks]
                    a, dpn, _ = _xscan_auc(sn, block)
                    if np.isfinite(a):
                        nulls.append((a, dpn))
            # z of the held-out separation d' against the pseudo-site null (robust centre / spread, so that a
            # pseudo-site landing on a faint undetected feature does not inflate it). d' is used rather than
            # the AUC because the AUC saturates at 1 on surfaces whose own texture is already separable.
            nulls = np.array(nulls).reshape(-1, 2)
            if len(nulls) >= 5:
                dn = nulls[:, 1]
                mu0, sd0 = np.median(dn), max(np.median(np.abs(dn - np.median(dn))) * 1.4826, 0.05)
            else:
                mu0, sd0, src = np.nan, np.nan, "no null available"
            rows.append(dict(defect=D.defect, bias=b, frames=",".join(map(str, ks)), auc=auc, auc_mode=mode,
                             null_auc_median=float(np.median(nulls[:, 0])) if len(nulls) else 0.5,
                             dprime=dp, null_dprime_median=mu0, null_dprime_sd=sd0, n_null=len(nulls), null_source=src,
                             z_auc=(dp - mu0) / sd0 if np.isfinite(dp) else np.nan))
    return pd.DataFrame(rows)


def instance_maps_raw(inst, d_mean):
    """frame-0 instance footprints shifted into every raw frame (for exclusion)."""
    foot = (inst >= 0).astype(float)
    return np.array([ndi.shift(foot, d_mean[k], order=0, mode="constant", cval=0) > 0.5 for k in range(len(d_mean))])


# ----------------------------------------------------------------------------- I-V + 6/7. states, in-gap
def extract_iv(cur, meta, defects, masks, tracks, inst_raw, offset_A):
    rows = []
    for _, D in defects.iterrows():
        mk = masks[D.defect]
        T = tracks[tracks.defect == D.defect].set_index("frame")
        for k in range(len(cur)):
            img = cur[k].astype(np.float64) - offset_A
            Ic, Ib, dI, nc, na, _ = cd._roi_stat(img, T.loc[k, "y_px"], T.loc[k, "x_px"], mk["core"], mk["ring"], inst_raw[k])
            rows.append(dict(defect=D.defect, frame=k, file=meta.file.iloc[k], bias=meta.bias.iloc[k], t_s=meta.t_s.iloc[k],
                             I_core=Ic, I_bg=Ib, dI=dI, n_core=nc, n_ring=na,
                             core_in_field=bool(nc == len(mk["core"][0])),
                             y_px=T.loc[k, "y_px"], x_px=T.loc[k, "x_px"], pos_std_px=T.loc[k, "pos_std_px"],
                             position_reliable=bool(T.loc[k, "position_reliable"])))
    return pd.DataFrame(rows)


def _robust_sd_from_pairs(diff):
    """sd of one scan from differences of two repeat scans (median-based, outlier-resistant)."""
    d = np.abs(np.asarray(diff, float))
    d = d[np.isfinite(d)]
    return float(np.median(d) * 1.4826 / np.sqrt(2)) if len(d) else np.nan


def _local_noise(bias, diff, window=7):
    """per-bias noise of one scan: rolling robust sd of the repeat-scan difference over neighbouring
    bias points (noise grows with current, so it is estimated locally)."""
    order = np.argsort(bias, kind="stable")
    ad = np.abs(np.asarray(diff, float)[order]) * 1.4826 / np.sqrt(2)
    loc = pd.Series(ad).rolling(window, center=True, min_periods=3).median().values
    fill = np.nanmedian(ad) if np.isfinite(ad).any() else np.nan
    loc = np.where(np.isfinite(loc), loc, fill)
    out = np.empty(len(order))
    out[order] = loc
    return out


def _deriv(x, y, w):
    """smoothed dy/dx on a possibly non-uniform grid; gaps are interpolated over and restored as NaN."""
    ok = np.isfinite(y)
    der = np.full(len(y), np.nan)
    if ok.sum() < max(3, w):
        return der
    yf = np.interp(x, x[ok], y[ok])
    dx = np.diff(x)
    if np.allclose(dx, dx.mean(), rtol=0.02):
        der = savgol_filter(yf, w, 2, deriv=1, delta=dx.mean())
    else:
        der = np.gradient(savgol_filter(yf, w, 2), x)
    der[~ok] = np.nan
    return der


def summarize(frames, auc, mcfg: MLConfig):
    """Per defect and bias: mean currents with repeat-scan SEM, excess current dI with a local repeat-noise
    z-score, cross-scan distinguishability, position reliability, dI/dV of core and surroundings and the
    excess conductance dG."""
    out = []
    for name, g in frames.groupby("defect", sort=False):
        g = g.sort_values("frame").reset_index(drop=True)
        A = auc[auc.defect == name].reset_index(drop=True)
        rows = []
        for q, (b, ks) in enumerate(cd.bias_groups(g.bias.values)):
            s = g.iloc[ks]
            a = A.iloc[q]
            assert np.isclose(a.bias, b)
            n = len(s)

            def rep(c):
                return (s[c].iloc[0] - s[c].iloc[-1]) if n > 1 else np.nan

            def sem(c):
                return s[c].std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            rows.append(dict(defect=name, bias=b, n_scans=n, t_s=s.t_s.mean(),
                             I_core=s.I_core.mean(), I_core_sem=sem("I_core"), I_bg=s.I_bg.mean(), I_bg_sem=sem("I_bg"),
                             dI=s.dI.mean(), dI_scan_diff=rep("dI"), I_bg_scan_diff=rep("I_bg"),
                             auc=a.auc, auc_mode=a.auc_mode, auc_null_median=a.null_auc_median, dprime=a.dprime,
                             z_auc=a.z_auc, null_source=a.null_source,
                             distinguishable=bool(np.isfinite(a.z_auc) and a.z_auc >= mcfg.z_auc),
                             position_reliable=bool(s.position_reliable.all()),
                             pos_std_px_max=float(s.pos_std_px.max()),
                             roi_in_field=bool(s.core_in_field.all())))
        S = pd.DataFrame(rows)
        S["dI_noise_per_scan"] = _local_noise(S.bias.values, S.dI_scan_diff.values)
        S["dI_se"] = S.dI_noise_per_scan / np.sqrt(S.n_scans)
        S["dI_z"] = S.dI / S.dI_se
        sb = S.groupby("bias")[["I_core", "I_bg"]].mean().sort_index()
        w = mcfg.savgol_window if len(sb) >= mcfg.savgol_window else max(3, (len(sb) - 1) // 2 * 2 + 1)
        for c in ("I_core", "I_bg"):
            der = _deriv(sb.index.values.astype(float), sb[c].values.astype(float), w)
            S["dIdV_" + c.split("_")[1]] = S.bias.map(dict(zip(sb.index, der)))
        S["dG"] = S.dIdV_core - S.dIdV_bg
        # polarity relative to the surroundings: 'enhanced' = defect carries more current magnitude
        S["polarity"] = np.where(S.bias == 0, "none",
                                 np.where(S.dI * np.sign(S.bias) > 0, "enhanced", "suppressed"))
        out.append(S)
    return pd.concat(out, ignore_index=True)


def current_noise_floor(summary):
    """noise of one scan's surroundings current at low current: robust sd of the repeat difference over the
    lower half of |I_bg|; without repeats, of the first differences along bias (learned, no fixed pA scale)."""
    s = summary.copy()
    low = s[np.abs(s.I_bg) <= np.nanmedian(np.abs(s.I_bg))]
    sd = _robust_sd_from_pairs(low.I_bg_scan_diff)
    if not np.isfinite(sd) or sd <= 0:
        sb = s.groupby("bias").I_bg.mean().sort_index()
        dd = np.diff(sb.values)
        dd = dd[np.abs(sb.values[1:]) <= np.nanmedian(np.abs(sb.values))]
        sd = _robust_sd_from_pairs(dd)
    return float(max(sd, 1e-16)) if np.isfinite(sd) else 1e-12


def _otsu_split(y):
    """exact 1-D two-class split maximising the between-class variance (Otsu / 1-D 2-means)."""
    v = np.sort(np.asarray(y, float)[np.isfinite(y)])
    best, thr = -1.0, np.nan
    for i in range(1, len(v)):
        lo, hi = v[:i], v[i:]
        s = len(lo) * len(hi) * (hi.mean() - lo.mean()) ** 2
        if s > best:
            best, thr = s, 0.5 * (v[i - 1] + v[i])
    return thr


def conduction_states(summary, mcfg: MLConfig, zero_bias_present=True, plateau_dec_per_V=0.2):
    """Surface conduction regimes, learned per bias branch (sample bias > 0 and < 0 are different bands):
    the surroundings' log10(|I_bg| / noise + 1) of the branch, with the 0 V point as anchor, is split into a
    low and a high class by the exact 1-D two-class optimum (Otsu = 1-D 2-means). 'Conducting' starts at the
    first bias from which the branch stays in the high class. The gap window is the contiguous
    non-conducting run containing 0 V. Conducting bias points whose log-current hardly rises
    (< plateau_dec_per_V decades per volt) are flagged as a current plateau: there the current is limited by
    something other than the local density of states (series resistance, saturation), so contrast there is
    not interpretable spectroscopically."""
    floor = current_noise_floor(summary)
    s = summary.groupby("bias")[["I_bg"]].mean().sort_index()
    b = s.index.values.astype(float)
    y = np.log10(np.abs(s.I_bg.values) / floor + 1)
    i0 = int(np.argmin(np.abs(b)))
    conducting = np.zeros(len(b), bool)
    thr = {}
    for side in (+1, -1):
        idx = np.where((np.sign(b) == side) & (np.arange(len(b)) != i0))[0]
        idx = idx[np.argsort(np.abs(b[idx]))]
        if len(idx) < 4:
            continue
        t = _otsu_split(np.r_[y[i0], y[idx]])
        above = y[idx] > t
        first = next((j for j in range(len(idx)) if above[j:].all()), None)
        if first is not None:
            conducting[idx[first:]] = True
        thr["pos" if side > 0 else "neg"] = float(t)
    win = np.zeros(len(b), bool)
    if not conducting[i0]:
        lo = hi = i0
        while lo - 1 >= 0 and not conducting[lo - 1]:
            lo -= 1
        while hi + 1 < len(b) and not conducting[hi + 1]:
            hi += 1
        win[lo:hi + 1] = True
    slope = np.abs(np.gradient(y, b)) if len(b) > 2 else np.full(len(b), np.nan)
    plateau = conducting & (slope < plateau_dec_per_V)
    st = pd.DataFrame({"bias": b, "log10_I_bg_over_noise": y, "log_slope_dec_per_V": slope, "conducting": conducting,
                       "in_gap_window": win, "current_plateau": plateau})
    st.attrs["noise_floor_A"] = floor
    st.attrs["branch_thresholds"] = thr
    st.attrs["gap_window_V"] = (float(b[win].min()), float(b[win].max())) if win.any() else (np.nan, np.nan)
    st.attrs["zero_bias_frame"] = bool(zero_bias_present)
    return st, None, thr


def onset_voltages(summary, floor, k_noise=10.0):
    """Apparent conduction onsets on each bias branch: the bias (linear interpolation in log|I|, moving out
    from 0 V) where |I| first exceeds k_noise x the learned noise floor and stays above it. Returned for the
    defect core and for its surroundings; the onset shift and apparent gap compare them."""
    thr = k_noise * floor
    rows = []
    for name, g in summary.groupby("defect", sort=False):
        g = g.groupby("bias")[["I_core", "I_bg"]].mean().sort_index()
        r = dict(defect=name, threshold_A=thr)
        for c, lab in (("I_core", "core"), ("I_bg", "bg")):
            for side in (+1, -1):
                sub = g[np.sign(g.index) == side]
                v = np.abs(sub.index.values)
                y = np.abs(sub[c].values)
                o = np.argsort(v)
                v, y = v[o], y[o]
                above = y > thr
                von = np.nan
                # first index from which the current stays above threshold
                for i in range(len(v)):
                    if above[i:].all():
                        if i == 0:
                            von = v[0]
                        else:
                            ly0, ly1 = np.log10(max(y[i - 1], 1e-30)), np.log10(y[i])
                            f = (np.log10(thr) - ly0) / (ly1 - ly0) if ly1 != ly0 else 0.0
                            von = v[i - 1] + np.clip(f, 0, 1) * (v[i] - v[i - 1])
                        break
                r[f"onset_{'pos' if side > 0 else 'neg'}_{lab}_V"] = side * von if np.isfinite(von) else np.nan
        r["apparent_gap_core_V"] = r["onset_pos_core_V"] - r["onset_neg_core_V"]
        r["apparent_gap_bg_V"] = r["onset_pos_bg_V"] - r["onset_neg_bg_V"]
        r["onset_shift_pos_V"] = r["onset_pos_core_V"] - r["onset_pos_bg_V"]
        r["onset_shift_neg_V"] = r["onset_neg_core_V"] - r["onset_neg_bg_V"]
        rows.append(r)
    return pd.DataFrame(rows)


def attach_states(S, states, mcfg: MLConfig, z_current=3.0):
    """Mid-gap state voltages: bias points inside the learned low-conduction window (bias != 0) at which the
    defect is (i) distinguishable across repeat scans (z_AUC), (ii) located reliably, and (iii) carries an
    excess or deficit current that is significant against the local repeat noise (|dI_z| >= z_current).
    'enhanced' = the defect conducts more than the surface there (extra in-gap tunnelling channel);
    'suppressed' = less (e.g. local band bending around a charged defect)."""
    key = np.round(states.bias, 3)
    S["surface_conducting"] = np.round(S.bias, 3).map(dict(zip(key, states.conducting))).astype(bool)
    S["in_gap_window"] = np.round(S.bias, 3).map(dict(zip(key, states.in_gap_window))).astype(bool)
    S["current_plateau"] = np.round(S.bias, 3).map(dict(zip(key, states.current_plateau))).astype(bool)
    S["in_gap_candidate"] = (~S.surface_conducting) & S.distinguishable & S.position_reliable & (S.bias != 0)
    S["current_significant"] = (np.abs(S.dI_z) >= z_current).values
    S["mid_gap_state"] = S.in_gap_window & S.distinguishable & S.position_reliable & S.current_significant & (S.bias != 0)
    S["mid_gap_type"] = np.where(S.mid_gap_state, S.polarity, "")
    return S


# ----------------------------------------------------------------------------- per-defect descriptors
def _null_sites(valid, inst, r, n, rng, centre=None, reach=None):
    """random surface sites for a null distribution: off every defect footprint and away from invalid pixels.
    When the defects fill the scan (no such site), fall back to any valid site at least two core radii from
    the defect centre and far enough from the scan edge for its ring."""
    m = int(np.ceil(2 * r)) + 2
    ok = valid & (ndi.binary_dilation(inst >= 0, iterations=m) == 0)
    ok = ndi.binary_erosion(ok, iterations=m)
    yy, xx = np.nonzero(ok)
    if len(yy) < 10 and centre is not None:
        ok = ndi.binary_erosion(valid, iterations=int(np.ceil(reach if reach is not None else m)) + 1)
        yy, xx = np.nonzero(ok)
        far = np.hypot(yy - centre[0], xx - centre[1]) >= 2 * r
        yy, xx = yy[far], xx[far]
    if len(yy) == 0:
        return []
    k = rng.choice(len(yy), size=min(n, len(yy)), replace=False)
    return list(zip(yy[k], xx[k]))


def _core_ring_contrast(img, cy, cx, core, ring):
    H, W = img.shape
    def vals(off):
        y = np.round(cy + off[0]).astype(int)
        x = np.round(cx + off[1]).astype(int)
        m = (y >= 0) & (y < H) & (x >= 0) & (x < W)
        v = img[y[m], x[m]]
        return v[np.isfinite(v)]
    c, r = vals(core), vals(ring)
    if len(c) < 3 or len(r) < 5:
        return np.nan
    return float(np.mean(c) - np.mean(r))


def _radial_profile(img, cy, cx, r_max, nbin):
    yy, xx = np.indices(img.shape)
    rr = np.hypot(yy - cy, xx - cx)
    edges = np.linspace(0, r_max, nbin + 1)
    prof = np.full(nbin, np.nan)
    for i in range(nbin):
        m = (rr >= edges[i]) & (rr < edges[i + 1]) & np.isfinite(img)
        if m.sum() >= 3:
            prof[i] = np.mean(img[m])
    return prof


def defect_descriptors(R, mcfg: MLConfig, n_null=40):
    """Per-defect descriptors for classification, from all three information sources:
    topography  - drift-corrected, levelled, time-averaged height (and lattice/deflection) maps: core-minus-ring
                  contrast as a z-score against random surface sites, and a radial profile;
    I-V         - normalised contrast asinh(dI / (|I_bg| + noise)) per bias, onsets and apparent gap;
    dI/dV       - log ratio of core to surroundings conductance per bias;
    plus the cross-scan distinguishability profile and the learned footprint shape."""
    S, defects, masks = R["summary"], R["defects"], R["masks"]
    d_mean = R["drift"]["mean"]
    rng = np.random.default_rng(mcfg.seed)
    inst = R["disc"]["inst"]
    floor = R["states"].attrs["noise_floor_A"]
    ons = onset_voltages(S, floor).set_index("defect")
    maps = {}
    for ch in ("topography", "lattice"):
        st = R["series"].channels.get(ch)
        if st is None:
            continue
        Al, valid = aligned_stack(st, d_mean, level=True)
        n_ok = valid.sum(0)
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            mean = np.where(n_ok >= max(3, 0.5 * len(st)), np.nanmean(Al, axis=0), np.nan)
        maps[ch] = (mean, n_ok >= max(3, 0.5 * len(st)))
    rows = []
    for _, D in defects.iterrows():
        mk = masks[D.defect]
        r_core = mk["r_core_px"]
        row = dict(defect=D.defect, r_eq_nm=D.r_eq_nm, r_core_nm=D.r_core_nm, ellipticity=D.ellipticity, area_px=D.area_px)
        for ch, (mp, valid) in maps.items():
            c0 = _core_ring_contrast(mp, D.y, D.x, mk["core"], mk["ring"])
            nul = [_core_ring_contrast(mp, y, x, mk["core"], mk["ring"]) for y, x in _null_sites(valid, inst, r_core, n_null, rng, (D.y, D.x),
                                                                                       float(np.hypot(*mk["ring"]).max()))]
            nul = np.array([v for v in nul if np.isfinite(v)])
            if len(nul) < 10:
                # one defect fills the scan: toroidal-shift null (the map is circularly shifted by >= 2 core
                # radii, which keeps its spatial statistics but moves the defect away from the masks)
                Hm, Wm = mp.shape
                tor = []
                for _ in range(4 * n_null):
                    sy, sx = rng.integers(0, Hm), rng.integers(0, Wm)
                    if min(sy, Hm - sy) ** 2 + min(sx, Wm - sx) ** 2 < (2 * r_core) ** 2:
                        continue
                    v = _core_ring_contrast(np.roll(mp, (sy, sx), axis=(0, 1)), D.y, D.x, mk["core"], mk["ring"])
                    if np.isfinite(v):
                        tor.append(v)
                    if len(tor) >= n_null:
                        break
                nul = np.array(tor)
            row[f"{ch}_null"] = "pseudo-sites" if len(nul) and len(tor if 'tor' in dir() else []) == 0 else "toroidal shifts"
            sd = 1.4826 * np.median(np.abs(nul - np.median(nul))) if len(nul) >= 10 else np.nan
            scale, unit = (1e12, "_pm") if ch == "topography" else (1.0, "")
            row[f"{ch}_contrast{unit}"] = c0 * scale
            row[f"{ch}_null_sd{unit}"] = sd * scale
            row[f"{ch}_z"] = (c0 - np.median(nul)) / sd if np.isfinite(sd) and sd > 0 else np.nan
            h = int(np.ceil(3 * max(r_core, 2)))
            y0, x0 = int(round(D.y)), int(round(D.x))
            crop = np.full((2 * h + 1, 2 * h + 1), np.nan)
            ys, xs = slice(max(0, y0 - h), y0 + h + 1), slice(max(0, x0 - h), x0 + h + 1)
            sub = mp[ys, xs]
            crop[ys.start - (y0 - h):ys.start - (y0 - h) + sub.shape[0], xs.start - (x0 - h):xs.start - (x0 - h) + sub.shape[1]] = sub
            row[f"_{ch}_crop"] = crop
            prof = _radial_profile(mp, D.y, D.x, 3 * max(r_core, 2), 6)
            ref = prof[-1] if np.isfinite(prof[-1]) else np.nanmean(prof)
            for i, v in enumerate(prof):
                row[f"{ch}_radial_{i}"] = (v - ref) / sd if np.isfinite(sd) and sd > 0 else np.nan
        o = ons.loc[D.defect]
        for c in ("onset_pos_core_V", "onset_neg_core_V", "onset_pos_bg_V", "onset_neg_bg_V", "apparent_gap_core_V",
                  "apparent_gap_bg_V", "onset_shift_pos_V", "onset_shift_neg_V"):
            row[c] = o[c]
        g = S[S.defect == D.defect].groupby("bias").agg(dI=("dI", "mean"), I_bg=("I_bg", "mean"), z=("z_auc", "mean"),
                                                         dIdV_core=("dIdV_core", "mean"), dIdV_bg=("dIdV_bg", "mean"),
                                                         pol=("polarity", "first"))
        row["_bias"] = g.index.values
        row["_contrast"] = np.arcsinh(g.dI.values / (np.abs(g.I_bg.values) + floor))
        fl = np.nanmedian(np.abs(g.dIdV_bg.values)) * 1e-2 + 1e-30
        row["_dlogG"] = np.log10((np.abs(g.dIdV_core.values) + fl) / (np.abs(g.dIdV_bg.values) + fl))
        sgn = np.where(g.pol == "enhanced", 1, np.where(g.pol == "suppressed", -1, 0))
        row["_zauc"] = np.clip(np.nan_to_num(g.z.values), 0, 10) * sgn
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- driver
def run_dataset(source, mcfg: MLConfig | None = None, verbose=True):
    """source: a folder of .ibw files, or a Series (series_from_arrays) from any instrument."""
    mcfg = mcfg or MLConfig()
    cfg = mcfg.base
    S = source if isinstance(source, Series) else load_ibw_series(source)
    meta = S.meta
    px, n = float(S.px_nm), S.current.shape[2]
    cur = S.current.astype(np.float64)
    FM = np.array([feature_map(c, px, n, cfg) for c in cur])
    t = meta.t_s.values / 60
    N = len(meta)
    # 1. drift
    meas, method, qc = drift_measurements(meta, S.channels.get("lattice"), FM, cfg)
    d_ls, _, rw = cd.solve_drift(N, rel=meas, lam=cfg.smooth_lam)
    d_mean, d_gp_std, gp_par = gp_drift(t, meas, N, robust_w=rw)
    # model uncertainty: where the GP posterior and the robust least-squares chain of the same measurements
    # disagree (e.g. a small systematic bias in many steps that the GP partly treats as noise), the
    # disagreement is added to the posterior std, so tracking reliability is not over-stated
    d_std = np.sqrt(d_gp_std ** 2 + (d_mean - d_ls) ** 2)
    if verbose:
        print(f"  drift: {method}, {len(meas)} measurements, GP std max {np.hypot(*d_gp_std.T).max() * px:.2f} nm, "
              f"GP-vs-LS max {np.hypot(*(d_mean - d_ls).T).max() * px:.2f} nm")
    # 2-3. discovery + spectral classes
    C1, C2, bias_sorted, groups, Al, valid = repeat_cubes(FM, d_mean, meta.bias.values, px, cfg)
    disc = discover(C1, C2, px, mcfg)
    cls, gmm, class_spectra, bic = spectral_classes(C1, C2, disc["inst"], mcfg)
    defects = defect_table(disc, cls, px)
    # an instance whose learned core is too small for the per-bias classifier (< 10 px, e.g. a single
    # scan-line glitch) cannot be characterised: it is reported as an unresolved candidate, not tracked
    # an instance whose centroid lies in the edge band cannot be told apart from filter edge effects and is
    # not covered by every frame: edge band = spatial-filter support (0.75 x the high-pass scale when the
    # high-pass is applied, else the border width) + the drift excursion towards that side
    H, W = disc["inst"].shape
    sup = 0.75 * cfg.hp_nm if n * px >= 5 * cfg.hp_nm else max(cfg.border_nm, 2 * cfg.lp_nm)
    lo_def = np.maximum(0, -d_mean.min(0)) * px
    hi_def = np.maximum(0, d_mean.max(0)) * px
    edge = ((defects.y_nm < sup + lo_def[0]) | (defects.y_nm > H * px - sup - hi_def[0]) |
            (defects.x_nm < sup + lo_def[1]) | (defects.x_nm > W * px - sup - hi_def[1]))
    small = defects.core_px < 10
    defects["unresolved_reason"] = np.where(small, "learned core < 10 px", np.where(edge, "edge band (filter support + drift)", ""))
    unresolved = defects[small | edge].copy()
    defects = defects[~(small | edge)].drop(columns="unresolved_reason").reset_index(drop=True)
    defects["defect"] = [f"D{i + 1}" for i in range(len(defects))]
    if verbose:
        print(f"  discovery [{disc['mode']}]: chi2 calibration {disc['chi2_calibration']:.2f}, anomalous fraction "
              f"{disc['anomalous_frac']:.3f}, {len(defects)} defects, {0 if gmm is None else gmm.n_components} spectral classes")
    out = dict(mcfg=mcfg, series=S, meta=meta, px_nm=px, FM=FM,
               drift=dict(meas=meas, method=method, qc=qc, mean=d_mean, std=d_std, gp_std=d_gp_std, ls=d_ls, params=gp_par),
               C1=C1, C2=C2, bias_sorted=bias_sorted, groups=groups, disc=disc, cls=cls, gmm=gmm, class_spectra=class_spectra,
               gmm_bic=bic, defects=defects, unresolved=unresolved)
    if len(defects) == 0:
        return out
    masks = learned_masks(disc, defects)
    tracks = gp_tracks(FM, d_mean, d_std, t, defects, masks, cfg)
    inst_raw = instance_maps_raw(disc["inst"], d_mean)
    # amplifier offset: the current at 0 V must be zero (an instrument fact, not a material prior);
    # without a 0 V frame no offset is removed and this is recorded
    z0 = np.isclose(meta.bias.values, 0.0, atol=1e-3)
    offset = float(np.median(cur[z0])) if z0.any() else 0.0
    frames = extract_iv(cur, meta, defects, masks, tracks, inst_raw, offset)
    auc = distinguishability(FM, d_mean, tracks, defects, masks, inst_raw, cd.bias_groups(meta.bias.values), px, mcfg)
    Sm = summarize(frames, auc, mcfg)
    states, sgmm, sbic = conduction_states(Sm, mcfg, zero_bias_present=bool(z0.any()))
    Sm = attach_states(Sm, states, mcfg)
    out.update(masks=masks, tracks=tracks, offset_A=offset, offset_from_zero_bias=bool(z0.any()), frames=frames, auc=auc,
               summary=Sm, states=states, states_gmm=sgmm, states_bic=sbic)
    out["descriptors"] = defect_descriptors(out, mcfg)
    return out


def _common_grid(biases):
    lo = max(np.min(b) for b in biases)
    hi = min(np.max(b) for b in biases)
    step = np.median(np.concatenate([np.diff(np.unique(np.round(b, 3))) for b in biases]))
    if hi - lo < 2 * step:   # no common range: use the union
        lo, hi = min(np.min(b) for b in biases), max(np.max(b) for b in biases)
    return np.round(np.arange(lo, hi + step / 2, step), 3)


def descriptor_matrix(results: dict):
    """Instances x features, with feature blocks: topography, shape, I-V, dI/dV, distinguishability."""
    inst, rows = [], []
    for ds, R in results.items():
        for d in R.get("descriptors", []):
            inst.append(f"{ds.replace('Dataset ', 'DS')}:{d['defect']}")
            rows.append(d)
    if not rows:
        return None
    grid = _common_grid([r["_bias"] for r in rows])
    blocks = {"topography": [], "shape": [], "I-V": [], "dI/dV": [], "distinguishability": []}
    names = {k: [] for k in blocks}
    topo_keys = [k for k in rows[0] if (k.startswith("topography_") or k.startswith("lattice_"))
                 and (k.endswith("_z") or "_radial_" in k)]
    for r in rows:
        blocks["topography"].append([r.get(k, np.nan) for k in topo_keys])
        blocks["shape"].append([r["r_eq_nm"], r["r_core_nm"], r["ellipticity"]])
        cur = np.interp(grid, r["_bias"], r["_contrast"], left=np.nan, right=np.nan)
        blocks["I-V"].append(np.r_[cur, r["onset_shift_pos_V"], r["onset_shift_neg_V"],
                                   r["apparent_gap_core_V"] - r["apparent_gap_bg_V"]])
        blocks["dI/dV"].append(np.interp(grid, r["_bias"], r["_dlogG"], left=np.nan, right=np.nan))
        blocks["distinguishability"].append(np.interp(grid, r["_bias"], r["_zauc"], left=np.nan, right=np.nan) / 10)
    names["topography"] = topo_keys
    names["shape"] = ["r_eq_nm", "r_core_nm", "ellipticity"]
    names["I-V"] = [f"contrast@{b:+.2f}V" for b in grid] + ["onset_shift_pos_V", "onset_shift_neg_V", "gap_change_V"]
    names["dI/dV"] = [f"dlogG@{b:+.2f}V" for b in grid]
    names["distinguishability"] = [f"zauc@{b:+.2f}V" for b in grid]
    return inst, rows, grid, {k: np.array(v, float) for k, v in blocks.items()}, names


def classify_defects(results: dict, seed=0, var_keep=0.9, k_max=6):
    """Unsupervised defect classes from topography + I-V + dI/dV (+ distinguishability profile + shape).
    Each feature is standardised across instances (missing -> 0 = population mean); each block is scaled by
    1/sqrt(#features) so every information source carries equal weight; PCA keeps 90 % of the variance;
    Ward clustering, number of classes chosen by the silhouette score (k = 1 if no k > 1 reaches 0.25)."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    dm = descriptor_matrix(results)
    if dm is None or len(dm[0]) < 2:
        return dict(table=pd.DataFrame(), Z=None, labels=[], grid=None)
    inst, rows, grid, blocks, names = dm
    Xs, block_of = [], []
    for k, B in blocks.items():
        if B.size == 0 or B.shape[1] == 0:
            continue
        with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            mu, sd = np.nanmean(B, 0), np.nanstd(B, 0)
        sd = np.nan_to_num(sd)
        Z = np.where(sd > 1e-12, (B - mu) / np.where(sd > 1e-12, sd, 1), 0.0)
        Z = np.nan_to_num(Z, nan=0.0)
        keep = sd > 1e-12
        if keep.sum() == 0:
            continue
        Xs.append(Z[:, keep] / np.sqrt(keep.sum()))
        block_of += [k] * int(keep.sum())
    X = np.hstack(Xs)
    n = len(inst)
    pca = PCA(random_state=seed).fit(X)
    nc = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), var_keep) + 1)
    nc = max(2, min(nc, n - 1, X.shape[1]))
    E = PCA(n_components=nc, random_state=seed).fit_transform(X)
    Zl = linkage(E, "ward")
    sil = {}
    for k in range(2, min(k_max, n - 1) + 1):
        lab = fcluster(Zl, k, "maxclust")
        if len(np.unique(lab)) > 1:
            sil[k] = float(silhouette_score(E, lab))
    k_best = max(sil, key=sil.get) if sil and max(sil.values()) >= 0.25 else 1
    lab = fcluster(Zl, k_best, "maxclust") if k_best > 1 else np.ones(n, int)
    # how much each block separates the chosen classes (between/total sum of squares)
    sep = {}
    for k in dict.fromkeys(block_of):
        cols = [i for i, b in enumerate(block_of) if b == k]
        Xb = X[:, cols]
        tot = ((Xb - Xb.mean(0)) ** 2).sum()
        btw = sum((lab == c).sum() * ((Xb[lab == c].mean(0) - Xb.mean(0)) ** 2).sum() for c in np.unique(lab))
        sep[k] = float(btw / tot) if tot > 0 else np.nan
    T = pd.DataFrame({"instance": inst, "defect_class": [f"C{c}" for c in lab], "pc1": E[:, 0], "pc2": E[:, 1]})
    for c in ("topography_z", "lattice_z", "topography_contrast_pm", "r_eq_nm", "onset_shift_pos_V", "onset_shift_neg_V",
              "apparent_gap_core_V", "apparent_gap_bg_V"):
        T[c] = [r.get(c, np.nan) for r in rows]
    return dict(table=T, Z=Zl, labels=inst, grid=grid, silhouette=sil, k=k_best, n_pc=nc,
                explained=float(np.cumsum(pca.explained_variance_ratio_)[nc - 1]), block_separation=sep,
                rows=rows, X=X)


# ----------------------------------------------------------------------------- cross-sweep consensus
def register_datasets(RA, RB, max_frac=0.25):
    """Offset of dataset B's frame 0 relative to dataset A's frame 0 (px, B ~ A shifted by s), from the
    sign-agnostic NCC of their drift-aligned repeat cubes at every common bias (best peak kept). Only for
    two series of the same scan size and stage position; returns None otherwise."""
    ma, mb = RA["meta"], RB["meta"]
    if not np.isclose(RA["px_nm"], RB["px_nm"], rtol=0.01) or ma.n_px.iloc[0] != mb.n_px.iloc[0]:
        return None
    for c in ("x_offset_m", "y_offset_m"):
        if c in ma and c in mb:
            size = RA["px_nm"] * ma.n_px.iloc[0] * 1e-9
            if abs(np.nanmedian(ma[c]) - np.nanmedian(mb[c])) > 0.05 * size:
                return None
    n = ma.n_px.iloc[0]
    best = None
    for q, b in enumerate(RA["bias_sorted"]):
        j = np.where(np.isclose(RB["bias_sorted"], b))[0]
        if not len(j):
            continue
        with __import__("warnings").catch_warnings():
            __import__("warnings").simplefilter("ignore", RuntimeWarning)
            a = np.nan_to_num(np.nanmean([RA["C1"][q], RA["C2"][q]], 0))
            c = np.nan_to_num(np.nanmean([RB["C1"][j[0]], RB["C2"][j[0]]], 0))
        dy, dx, pk, sg = cd.ncc_shift(a, c, int(max_frac * n))
        if sg > 0 and (best is None or pk > best[2]):
            best = (dy, dx, pk, b)
    return best


def match_sweeps(RA, RB, tol_k=1.0):
    """Physical-defect correspondence between two sweeps of the same area (registration above, then
    nearest neighbour within tol_k x the larger core radius, one-to-one)."""
    reg = register_datasets(RA, RB)
    if reg is None or "defects" not in RA or "defects" not in RB:
        return pd.DataFrame(), reg
    A, B = RA["defects"], RB["defects"]
    rows = []
    used = set()
    pairs = []
    for _, a in A.iterrows():
        for _, b in B.iterrows():
            d = np.hypot(b.y - (a.y + reg[0]), b.x - (a.x + reg[1]))
            pairs.append((d, a.defect, b.defect, max(a.r_core_nm, b.r_core_nm) / RA["px_nm"]))
    for d, na, nb, rc in sorted(pairs):
        if na in used or nb in used or d > tol_k * max(rc, 3):
            continue
        used |= {na, nb}
        rows.append(dict(defect_A=na, defect_B=nb, residual_nm=d * RA["px_nm"]))
    return pd.DataFrame(rows), reg


def sweep_consensus(RA, RB, matches):
    """Per matched physical defect and common bias: mid-gap flags in each sweep and their agreement."""
    out = []
    for _, m in matches.iterrows():
        a = RA["summary"][RA["summary"].defect == m.defect_A].groupby("bias").agg(
            midgap_A=("mid_gap_state", "any"), type_A=("mid_gap_type", "first"), dI_z_A=("dI_z", "mean"),
            window_A=("in_gap_window", "any"))
        b = RB["summary"][RB["summary"].defect == m.defect_B].groupby("bias").agg(
            midgap_B=("mid_gap_state", "any"), type_B=("mid_gap_type", "first"), dI_z_B=("dI_z", "mean"),
            window_B=("in_gap_window", "any"))
        j = a.join(b, how="inner").reset_index()
        j.insert(0, "defect_B", m.defect_B)
        j.insert(0, "defect_A", m.defect_A)
        j["consensus"] = np.where(j.midgap_A & j.midgap_B & (j.type_A == j.type_B), "both sweeps",
                                  np.where(j.midgap_A | j.midgap_B, "one sweep only", ""))
        out.append(j)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
