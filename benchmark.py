"""Benchmark classical restoration methods on synthetic fog, low light and noise.

    python benchmark.py                          # sample images bundled with scikit-image
    python benchmark.py --images path/to/folder  # your own clean images (e.g. VisDrone frames)

Writes results/benchmark.csv, results/benchmark.md and example figures to results/.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from restore import DEGRADATIONS, METHODS, psnr, ssim
from restore.degrade import add_fog
from restore.methods import dehaze_dcp

OUT = Path("results")
LABELS = {"fog": "Fog", "low_light": "Low light + sensor noise", "noise": "Gaussian noise (σ=25)"}


def load_images(folder: str | None, max_side: int, limit: int) -> dict[str, np.ndarray]:
    if folder:
        paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:limit]
        raw = {p.stem: cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in paths}
    else:
        from skimage import data

        raw = {"coffee": data.coffee(), "chelsea": data.chelsea(),
               "rocket": data.rocket(), "motorcycle": data.stereo_motorcycle()[0]}
    imgs = {}
    for name, im in raw.items():
        s = max_side / max(im.shape[:2])
        if s < 1:
            im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        imgs[name] = im.astype(np.float32) / 255
    return imgs


def run(imgs: dict[str, np.ndarray]) -> tuple[pd.DataFrame, dict]:
    rows, examples = [], {}
    for deg_name, degrade in DEGRADATIONS.items():
        for img_name, clean in imgs.items():
            bad = degrade(clean)
            rows.append(dict(degradation=deg_name, method="(degraded input)", image=img_name,
                             psnr=psnr(clean, bad), ssim=ssim(clean, bad), ms=0.0))
            outs = {}
            for m_name, method in METHODS[deg_name].items():
                t0 = time.perf_counter()
                out = method(bad)
                ms = (time.perf_counter() - t0) * 1000
                rows.append(dict(degradation=deg_name, method=m_name, image=img_name,
                                 psnr=psnr(clean, out), ssim=ssim(clean, out), ms=ms))
                outs[m_name] = out
            if img_name not in examples.get(deg_name, {}) and deg_name not in examples:
                examples[deg_name] = {"name": img_name, "clean": clean, "bad": bad, "outs": outs}
    return pd.DataFrame(rows), examples


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    summary = (df.groupby(["degradation", "method"], sort=False)
                 .agg(psnr=("psnr", "mean"), ssim=("ssim", "mean"), ms=("ms", "mean"))
                 .reset_index())
    return summary.round({"psnr": 2, "ssim": 3, "ms": 0})


def write_markdown(summary: pd.DataFrame, n_images: int, path: Path) -> None:
    lines = [f"Mean over {n_images} images. Best method per degradation in bold.", ""]
    for deg in summary.degradation.unique():
        part = summary[summary.degradation == deg]
        best = part[part.method != "(degraded input)"].psnr.idxmax()
        lines += [f"### {LABELS[deg]}", "", "| Method | PSNR (dB) ↑ | SSIM ↑ | Time (ms) |", "|---|---|---|---|"]
        for i, r in part.iterrows():
            name = f"**{r.method}**" if i == best else r.method
            t = "-" if r.method == "(degraded input)" else f"{r.ms:.0f}"
            lines.append(f"| {name} | {r.psnr:.2f} | {r.ssim:.3f} | {t} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def example_figure(ex: dict, deg: str, path: Path) -> None:
    panels = [("Clean", ex["clean"]), ("Degraded", ex["bad"])] + list(ex["outs"].items())
    fig, axes = plt.subplots(1, len(panels), figsize=(2.7 * len(panels), 2.9))
    for ax, (title, im) in zip(axes, panels):
        ax.imshow(np.clip(im, 0, 1))
        sub = "" if title == "Clean" else f"\n{psnr(ex['clean'], im):.1f} dB / {ssim(ex['clean'], im):.2f}"
        ax.set_title(title + sub, fontsize=9)
        ax.axis("off")
    fig.suptitle(LABELS[deg], fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def transmission_figure(clean: np.ndarray, path: Path) -> None:
    """Compare the transmission map estimated by the dark channel prior with the true one."""
    foggy, t_true = add_fog(clean)
    _, t_est = dehaze_dcp(foggy, return_transmission=True)
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9))
    for ax, (title, im, cmap) in zip(axes, [("Foggy input", foggy, None), ("True transmission", t_true, "viridis"),
                                            ("DCP estimate", t_est, "viridis")]):
        ax.imshow(im, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    err = float(np.abs(t_est - t_true).mean())
    fig.suptitle(f"Dark channel prior: mean absolute transmission error {err:.3f}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", help="folder of clean images (default: scikit-image samples)")
    ap.add_argument("--max-side", type=int, default=512, help="resize so the longest side is at most this")
    ap.add_argument("--limit", type=int, default=50, help="max number of images to use")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    imgs = load_images(args.images, args.max_side, args.limit)
    df, examples = run(imgs)
    df.round(4).to_csv(OUT / "benchmark.csv", index=False)
    summary = summarize(df)
    write_markdown(summary, len(imgs), OUT / "benchmark.md")
    for deg, ex in examples.items():
        example_figure(ex, deg, OUT / f"example_{deg}.png")
    transmission_figure(next(iter(imgs.values())), OUT / "dcp_transmission.png")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
