"""
synth_benchmark.py - ground-truth test of cafm_ml.py on a synthetic bias series of a DIFFERENT material.

Nothing about this material is given to the framework; it only receives the image arrays, the bias of each
frame, the pixel size and the frame times (through ml.series_from_arrays), exactly as for real data.

Synthetic material (deliberately unlike the MoS2 data):
  band edges Ec = +0.70 V, Ev = -1.10 V (sample bias), a true zero-current gap, leakage 2 pA/V;
  51 nm field, 0.40 nm px (128 px), no atomic lattice (drift must come from the current images);
  bias -1.8..+1.8 V in 0.1 V steps, swept DOWN from +1.8 V, two scans per bias, 15 s per frame;
  amplifier offset -15 pA, white noise 1.5 pA + 3 %, per-line gain (2 %) and offset (0.5 pA) jitter;
  smooth non-linear drift (about 2 nm in y, 1 nm in x); a weak conductance texture of the surface.
Two defect types, three of each, at random separated positions:
  'A' donor-like:    in-gap state at -0.45 V (current switches on below it), band current -40 %,
                     topographic depression -40 pm;
  'B' acceptor-like: in-gap state at +0.35 V (current switches on above it), band current +30 %,
                     topographic protrusion +50 pm.
Scores: drift RMSE, detection precision/recall, classification ARI, mid-gap range Jaccard per defect.

Usage:  python synth_benchmark.py [output_folder] [seed]
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cafm_ml as ml

EC, EV = 0.70, -1.10
PX, NPX = 0.40, 128
STATE = {"A": (-0.45, -40e-12), "B": (+0.35, +40e-12)}   # level (V), in-gap current amplitude (A)
BAND_FACTOR = {"A": -0.40, "B": +0.30}
TOPO = {"A": -40e-12, "B": +50e-12}
S_CUR_NM, S_TOPO_NM, W_STATE = 1.2, 1.0, 0.08


def surface_iv(V):
    sp = lambda z: np.log1p(np.exp(np.clip(z, -50, 50)))
    return 100e-12 * sp((V - EC) / 0.06) ** 1.5 - 60e-12 * sp((EV - V) / 0.06) ** 1.5 + 2e-12 * V


def ingap_current(kind, V):
    lev, amp = STATE[kind]
    if amp > 0:
        return amp * norm.cdf((V - lev) / W_STATE)
    return amp * norm.cdf((lev - V) / W_STATE)


def truth_midgap(kind, biases):
    """bias points strictly inside the gap (not 0 V) where the defect's in-gap state carries >= 10 % of its
    full in-gap current."""
    lev, amp = STATE[kind]
    b = np.asarray(biases)
    on = np.abs(ingap_current(kind, b)) >= 0.1 * abs(amp)
    return set(np.round(b[(b > EV) & (b < EC) & (np.abs(b) > 1e-6) & on], 3))


def make_series(seed=0):
    rng = np.random.default_rng(seed)
    bias = np.round(np.repeat(np.arange(1.8, -1.8001, -0.1), 2), 3)
    N = len(bias)
    t_s = np.arange(N) * 15.0
    T = t_s[-1] / 60
    tm = t_s / 60
    dy = 1.5 * tm / T + 0.4 * np.sin(2 * np.pi * tm / (0.7 * T))
    dx = -1.0 * (tm / T) ** 2 + 0.3 * np.sin(2 * np.pi * tm / (0.45 * T) + 1.0)
    drift_nm = np.c_[dy - dy[0], dx - dx[0]]
    # defects: random separated positions, away from the edges (nm, frame-0 coordinates)
    L = NPX * PX
    pos = []
    while len(pos) < 6:
        p = rng.uniform(7, L - 7, 2)
        if all(np.hypot(*(p - q)) > 9 for q in pos):
            pos.append(p)
    kinds = ["A", "B", "A", "B", "A", "B"]
    truth = pd.DataFrame({"y_nm": [p[0] for p in pos], "x_nm": [p[1] for p in pos], "kind": kinds})
    # static random fields on a padded grid (nm coordinates -> sampled at drifted positions)
    pad = 16
    G = NPX + 2 * pad
    texture = ndi.gaussian_filter(rng.normal(size=(G, G)), 2.0 / PX)
    texture /= texture.std()
    rough = ndi.gaussian_filter(rng.normal(size=(G, G)), 3.0 / PX)
    rough = 15e-12 * rough / rough.std()
    yy, xx = np.indices((NPX, NPX)) * PX
    cur, topo = [], []
    for k in range(N):
        Y, X = yy - drift_nm[k, 0], xx - drift_nm[k, 1]       # feature at p appears at p + d_k
        coords = [Y / PX + pad, X / PX + pad]
        tex = ndi.map_coordinates(texture, coords, order=1)
        rgh = ndi.map_coordinates(rough, coords, order=1)
        V = bias[k]
        Is = surface_iv(V)
        img = Is * (1 + 0.15 * tex)
        h = rgh.copy()
        for (py, px_), kd in zip(pos, kinds):
            r2 = (Y - py) ** 2 + (X - px_) ** 2
            f = np.exp(-r2 / (2 * S_CUR_NM ** 2))
            img = img + f * (BAND_FACTOR[kd] * Is + ingap_current(kd, V))
            h = h + TOPO[kd] * np.exp(-r2 / (2 * S_TOPO_NM ** 2))
        img = img + rng.normal(0, 1.5e-12, img.shape) + 0.03 * np.abs(img) * rng.normal(size=img.shape)
        img = img * (1 + 0.02 * rng.normal(size=(NPX, 1))) + 0.5e-12 * rng.normal(size=(NPX, 1))
        img = img - 15e-12
        plane = (rng.normal() * yy + rng.normal() * xx) * 2e-12
        h = h + plane + 20e-12 * rng.normal(size=(NPX, 1)) + rng.normal(0, 8e-12, h.shape)
        cur.append(img.astype(np.float32))
        topo.append(h.astype(np.float32))
    S = ml.series_from_arrays(np.array(cur), bias, PX, t_s=t_s, topography=np.array(topo), name=f"synthetic_seed{seed}")
    return S, truth, drift_nm


def score(R, truth, drift_nm, cls):
    px = R["px_nm"]
    est = R["drift"]["mean"] * px
    rmse = np.sqrt(np.mean((est - drift_nm) ** 2, axis=0))
    D = R["defects"]
    out = dict(drift_rmse_y_nm=rmse[0], drift_rmse_x_nm=rmse[1],
               drift_true_range_nm=float(np.ptp(drift_nm, axis=0).max()),
               n_true=len(truth), n_detected=len(D), n_unresolved=len(R["unresolved"]))
    if len(D) == 0:
        return out, pd.DataFrame()
    C = np.hypot(D.y_nm.values[:, None] - truth.y_nm.values[None], D.x_nm.values[:, None] - truth.x_nm.values[None])
    ri, ci = linear_sum_assignment(C)
    ok = C[ri, ci] <= 1.5
    m = pd.DataFrame({"defect": D.defect.values[ri[ok]], "true_index": ci[ok], "kind": truth.kind.values[ci[ok]],
                      "loc_error_nm": C[ri, ci][ok]})
    out.update(precision=ok.sum() / len(D), recall=ok.sum() / len(truth), median_loc_error_nm=float(np.median(m.loc_error_nm)))
    # classification against the true type
    from sklearn.metrics import adjusted_rand_score
    if len(cls.get("table", [])):
        lab = dict(zip(cls["table"].instance.str.split(":").str[1], cls["table"].defect_class))
        m["class"] = m.defect.map(lab)
        out["classification_ARI_true_defects"] = adjusted_rand_score(m.kind, m["class"]) if len(m) > 1 else np.nan
        # every reported defect, unmatched ones labelled 'none' (false positives should form their own class)
        kind_all = D.defect.map(dict(zip(m.defect, m.kind))).fillna("none")
        out["classification_ARI_all_reported"] = adjusted_rand_score(kind_all, D.defect.map(lab))
        out["n_classes"] = cls["k"]
    out["n_false_positive_interior"] = int(len(D) - ok.sum())
    # mid-gap ranges
    S = R["summary"]
    jac = []
    for _, r in m.iterrows():
        g = S[S.defect == r.defect]
        pred = set(np.round(g.bias[g.mid_gap_state & (g.polarity == "enhanced")], 3))
        tru = truth_midgap(r.kind, g.bias.unique())
        jac.append(len(pred & tru) / len(pred | tru) if (pred | tru) else 1.0)
        m.loc[_, "pred_midgap_V"] = ";".join(f"{v:+.1f}" for v in sorted(pred))
        m.loc[_, "true_midgap_V"] = ";".join(f"{v:+.1f}" for v in sorted(tru))
    m["midgap_jaccard"] = jac
    out["midgap_jaccard_mean"] = float(np.mean(jac))
    out["learned_gap_window_V"] = R["states"].attrs["gap_window_V"]
    out["true_gap_V"] = (EV, EC)
    return out, m


def main(out_dir, seed=0):
    os.makedirs(out_dir, exist_ok=True)
    S, truth, drift_nm = make_series(seed)
    R = ml.run_dataset(S, ml.MLConfig())
    cls = ml.classify_defects({"synthetic": R})
    summ, per = score(R, truth, drift_nm, cls)
    pd.DataFrame([summ]).to_csv(os.path.join(out_dir, f"synthetic_seed{seed}_scores.csv"), index=False)
    per.to_csv(os.path.join(out_dir, f"synthetic_seed{seed}_per_defect.csv"), index=False)
    truth.to_csv(os.path.join(out_dir, f"synthetic_seed{seed}_truth.csv"), index=False)
    return R, truth, drift_nm, cls, summ, per


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.getcwd(), "synthetic_outputs")
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    *_, summ, per = main(out, seed)
    print(pd.Series(summ).to_string())
    print(per.to_string(index=False))
