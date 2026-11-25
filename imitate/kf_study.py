# object estimate error latest vs kalman vs contact aware kalman
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .estimator import track

METHODS = {"latest": None, "kf_fixed_q": dict(adaptive=False), "kf_high_q": dict(adaptive=False, q_free=3.0),
           "kf_contact_q_short": dict(adaptive=True, window=2), "kf_contact_q": dict(adaptive=True, window=8),
           "kf_contact_q_decay": dict(adaptive=True, window=8, tau=0.05)}


def onset_mask(contact, times, window=0.3):
    m = np.zeros(len(contact), bool)
    starts = [times[i] for i in range(1, len(contact)) if contact[i] and not contact[i - 1]]
    for s in starts:
        m |= (times >= s) & (times < s + window)
    return m


def study(aligned_dir):
    errs = {k: {"free": [], "onset": []} for k in METHODS}
    for csv in sorted(p for p in Path(aligned_dir).glob("ep_*.csv") if not p.name.endswith(".obj.csv")):
        df = pd.read_csv(csv)
        msgs = pd.read_csv(f"{csv}.obj.csv").sort_values("recv").to_dict("records")
        t = df["t"].to_numpy()
        contact = df["contact_in_contact"].to_numpy() > 0.5
        truth = df[["truth_x", "truth_y"]].to_numpy()
        ok = (df["obj_valid"].to_numpy() > 0) & (np.abs(truth).sum(1) > 0)
        onset = onset_mask(contact, t)
        for name, kw in METHODS.items():
            est = df[["obj_x", "obj_y"]].to_numpy() if kw is None else track(msgs, t, contact, **kw)[:, :2]
            e = np.linalg.norm(est - truth, axis=1)
            errs[name]["onset"] += e[ok & onset].tolist()
            errs[name]["free"] += e[ok & ~onset].tolist()
    rows = {}
    for name, d in errs.items():
        rows[name] = {reg: dict(mean_mm=1e3 * float(np.mean(v)) if v else None,
                                p90_mm=1e3 * float(np.percentile(v, 90)) if v else None, n=len(v)) for reg, v in d.items()}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aligned", default="data/aligned/base")
    a = ap.parse_args()
    rows = study(a.aligned)
    print(f"{'method':<14}{'free mean':>11}{'free p90':>10}{'onset mean':>12}{'onset p90':>11}")
    for k, r in rows.items():
        f, o = r["free"], r["onset"]
        fmt = lambda v: f"{v:.1f}" if v is not None else "-"
        print(f"{k:<14}{fmt(f['mean_mm']):>11}{fmt(f['p90_mm']):>10}{fmt(o['mean_mm']):>12}{fmt(o['p90_mm']):>11}")
    (Path(a.aligned) / "kf_study.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
