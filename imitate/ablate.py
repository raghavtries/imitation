# ablations for timing drops and demo quality
import argparse
import csv
import json
from pathlib import Path

from .collect import collect_episode
from .dataset import FeatureCfg
from .evaluate import evaluate
from .export_lerobot import export
from .sync import sync_dir
from .train import train
from .validate import validate

VARIANTS = {
    "base": dict(raw="clean"),
    "act_offset_50ms": dict(raw="clean", act_offset=0.05),
    "act_offset_100ms": dict(raw="clean", act_offset=0.10),
    "act_offset_200ms": dict(raw="clean", act_offset=0.20),
    "obj_offset_100ms": dict(raw="clean", obj_offset=-0.10),
    "obj_offset_250ms": dict(raw="clean", obj_offset=-0.25),
    "obj_drop_30": dict(raw="clean", obj_drop=0.3),
    "obj_drop_60": dict(raw="clean", obj_drop=0.6),
    "obj_drop_85": dict(raw="clean", obj_drop=0.85),
    "unfiltered": dict(raw="clean", filter=False),
    "noisy_demos": dict(raw="noisy"),
    "noisy_unfiltered": dict(raw="noisy", filter=False),
    "quarter_data": dict(raw="clean", frac=0.25),
    "latest_obs": dict(raw="clean", estimator="latest"),
    "no_contact": dict(raw="clean", contact=False),
    "diverse_demos": dict(raw="diverse"),
}
RAW = {"clean": dict(noise=0.0, p_side=0.0), "noisy": dict(noise=0.04, p_side=0.0), "diverse": dict(noise=0.0, p_side=0.5),
       "side25": dict(noise=0.0, p_side=0.25)}
DIVERSITY = {"clean": 0.0, "side25": 0.25, "diverse": 0.5}
ARCH_LIST = ["single", "chunk", "diffusion"]
OBS_CONDITIONS = {"nominal": dict(cam_drop=0.05, cam_latency=0.04), "delayed": dict(cam_drop=0.05, cam_latency=0.15),
                  "missing": dict(cam_drop=0.5, cam_latency=0.04)}


def ensure_raw(root, name, episodes, noise=0.0, p_side=0.0):
    d = root / "raw" / name
    if d.exists() and len(list(d.glob("ep_*"))) >= episodes:
        return d
    print(f"collect {name}: {episodes} eps, noise {noise}, p_side {p_side}", flush=True)
    for i in range(episodes):
        collect_episode(d / f"ep_{i:06d}", seed=i, noise=noise, p_side=p_side)
    return d


def prepare(root, name, cfg):
    raw = root / "raw" / cfg["raw"]
    aligned = root / "aligned" / name
    sk = {k: cfg[k] for k in ("act_offset", "obj_offset", "obj_drop") if k in cfg}
    sync_dir(raw, aligned, **sk)
    summary, report = validate(raw, aligned, min_valid=0.0 if "obj_drop" in cfg else 0.8)
    eps = [k for k, v in report.items() if v["passed"] or not cfg.get("filter", True)]
    eps = eps[: max(1, int(len(eps) * cfg.get("frac", 1.0)))] if eps else []
    if eps:
        export(aligned, root / "lerobot" / name, eps)
    return summary, eps


def run_variant(root, name, cfg, epochs, eval_eps, arch="single"):
    summary, eps = prepare(root, name, cfg)
    if not eps:
        print(f"{name:<20} no episodes passed validation", flush=True)
        return dict(variant=name, episodes=0, passed=0, val_loss=None, success=None, steps_on_success=None, n=0)
    fc = FeatureCfg(estimator=cfg.get("estimator", "kf"), contact=cfg.get("contact", True))
    _, hist = train(root / "lerobot" / name, root / "ckpt" / f"{name}.pt", epochs=epochs, log=False, cfg=fc, arch=arch)
    ev = evaluate(str(root / "ckpt" / f"{name}.pt"), eval_eps)
    ev.pop("per_seed")
    row = dict(variant=name, episodes=len(eps), passed=summary["passed"], val_loss=round(hist[-1][1], 4), **ev)
    print(f"{name:<20} eps {len(eps):>4}  val {row['val_loss']:.4f}  success {ev['success']:.2f}", flush=True)
    return row


def write(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"-> {path}")


def suite_diversity(root, epochs, eval_eps):
    rows = []
    for raw, p in DIVERSITY.items():
        _, eps = prepare(root, f"div_{raw}", dict(raw=raw))
        for arch in ARCH_LIST:
            ck = root / "ckpt" / f"div_{raw}_{arch}.pt"
            train(root / "lerobot" / f"div_{raw}", ck, epochs=epochs, log=False, arch=arch)
            ev = evaluate(str(ck), eval_eps)
            ev.pop("per_seed")
            rows.append(dict(p_side=p, arch=arch, episodes=len(eps), **ev))
            print(f"p_side {p:<5} {arch:<10} success {ev['success']:.2f}  progress {ev['progress']:.2f}", flush=True)
    write(rows, root / "diversity.csv")


def suite_contact(root, epochs, eval_eps, arch="diffusion", raw="diverse"):
    rows = []
    _, eps = prepare(root, f"contact_{raw}", dict(raw=raw))
    for contact in [True, False]:
        ck = root / "ckpt" / f"contact_{raw}_{arch}_{int(contact)}.pt"
        train(root / "lerobot" / f"contact_{raw}", ck, epochs=epochs, log=False, arch=arch, cfg=FeatureCfg(contact=contact))
        for cond, kw in OBS_CONDITIONS.items():
            ev = evaluate(str(ck), eval_eps, **kw)
            ev.pop("per_seed")
            rows.append(dict(arch=arch, contact=contact, condition=cond, **ev))
            print(f"contact {str(contact):<6} {cond:<8} success {ev['success']:.2f}  progress {ev['progress']:.2f}", flush=True)
    write(rows, root / "contact.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--eval_eps", type=int, default=50)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--suite", default="variants", choices=["variants", "diversity", "contact"])
    ap.add_argument("--arch", default="single", choices=ARCH_LIST)
    a = ap.parse_args()
    root = Path(a.root)
    for name, kw in RAW.items():
        ensure_raw(root, name, a.episodes, **kw)
    if a.suite == "diversity":
        return suite_diversity(root, a.epochs, a.eval_eps)
    if a.suite == "contact":
        return suite_contact(root, a.epochs, a.eval_eps, a.arch if a.arch != "single" else "diffusion")
    rows = [run_variant(root, n, c, a.epochs, a.eval_eps, a.arch) for n, c in VARIANTS.items() if not a.only or n in a.only]
    write(rows, root / "ablation.csv")


if __name__ == "__main__":
    main()
