"""Compare Model X scattering with Subotnik's Figs. 2 and 3 and stationary quantum flux."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from check_afssh_model_x import (
    CHANNELS,
    MOMENTA,
    TabulatedModelX,
    save_rows,
)
from scipy.ndimage import binary_dilation, convolve

from examples.namd.tully_scattering_reference import quantum_channels
from pyqed.models.tully import ScatteringModel

# Figure 2 in the author PDF, page 6. The embedded bitmap is 749 x 478.
# Each tuple contains the first/last horizontal tick, vertical zero, and
# the number of vertical pixels per unit of probability.
PANELS = {"R_lower": (49, 348, 197, 192 / 0.25), "R_middle": (442, 741, 197, 160 / 0.25),
          "T_lower": (49, 348, 442, 192 / 0.8), "T_upper": (442, 741, 442, 192 / 0.2)}
# Figure 3 on page 7 has its own tick positions and a 734 x 468 bitmap.
PHASE_PANELS = {"R_lower": (48, 341, 192, 188 / 0.25), "R_middle": (433, 726, 192, 156 / 0.25),
                "T_lower": (48, 341, 432, 188 / 0.8), "T_upper": (433, 726, 432, 188 / 0.2)}
PUBLISHED_HASH = "b3567169159449122ccdb390b5e0d57cafc0d65c05688e7bdbe4fb6154cf7139"


def digitize(pdf, output, figure):
    import pymupdf

    if sha256(pdf.read_bytes()).hexdigest() != PUBLISHED_HASH:
        raise ValueError("Use the author PDF linked in the results README for this pixel calibration.")
    with pymupdf.open(pdf) as doc:
        page = doc[5 if figure == 2 else 6]
        pix = pymupdf.Pixmap(doc, page.get_images()[0][0])
        rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        shape = (478, 749, 3) if figure == 2 else (468, 734, 3)
        assert rgb.shape == shape and f"Figure {figure}." in page.get_text()
        red, green, blue = rgb.astype(int).transpose(2, 0, 1)
    warm = (red - green > 65) & (red - blue > 45) & (red > 115)
    highest = np.maximum.reduce([red, green, blue])
    darkest = (highest < 75) & (highest - np.minimum.reduce([red, green, blue]) < 28)
    cool = (blue - red >= 8) & (blue - green >= 7) & (green < 205) & (blue > 85)
    cool &= ~binary_dilation(warm, iterations=2)
    cool &= ~binary_dilation(darkest, iterations=1)
    cool &= convolve(cool.astype(int), np.ones((3, 3), int)) >= 2
    masks = {"afssh": warm, "fssh": cool, "quantum": darkest & ~binary_dilation(cool)}
    rows, strokes = [], []
    panels = PANELS if figure == 2 else PHASE_PANELS
    for channel, (x0, x1, zero, scale) in panels.items():
        for method, mask in masks.items():
            cropped = mask.copy()
            if channel == "T_upper":
                if figure == 2:
                    cropped[251:310, 443:685] = False
                else:
                    cropped[245:302, 438:683] = False
            top = zero - (190 if figure == 2 else 186)
            bottom = zero - 2 if method == "quantum" else zero + 1
            if method != "quantum":
                for x in range(round(x0 + (x1 - x0) / 10), x1 + 1):
                    pixels = np.flatnonzero(cropped[top:bottom + 1, x]) + top
                    for group in np.split(pixels, np.flatnonzero(np.diff(pixels) > 1) + 1):
                        if group.size:
                            strokes.append({"channel": channel, "method": method, "k": (x - x0) * 30 / (x1 - x0),
                                            "low": max(0, (zero - group[-1] - 0.5) / scale),
                                            "high": max(0, (zero - group[0] + 0.5) / scale)})
            if method == "fssh":
                # The embedded JPEG has colored fringes where black and red
                # strokes meet. Only separated dashes support numeric readings.
                cropped &= ~binary_dilation(warm | darkest, iterations=3)
            for k in np.arange(3, 30.01, 0.25):
                x_pixel = x0 + (x1 - x0) * k / 30
                x = round(x_pixel)
                # Breaks in the dashed trace can span several columns. For
                # the solid curves search just one pixel left and right.
                reach = 3 if method == "fssh" else 1
                left, right = max(x0 + 2, x - reach), min(x1, x + reach)
                yy, xx = np.nonzero(cropped[top:bottom + 1, left:right + 1])
                if not len(yy):
                    continue  # Occluded curves remain missing.
                yy += top
                columns = np.unique(xx)
                centers = np.array([np.median(yy[xx == col]) for col in columns])
                center = np.interp(x_pixel, left + columns, centers)
                # A tall stroke at one x or disjoint dashes give only a range.
                bracketed = columns[0] + left - 0.5 <= x_pixel <= columns[-1] + left + 0.5
                resolved = (bracketed and max(np.ptp(yy[xx == col]) for col in columns) <= 10
                            and np.ptp(centers) <= 18)
                # A stroke centered on the baseline represents zero.
                value = max(0.0, (zero - center) / scale) if zero - center > 1.5 else 0.0
                rows.append({"channel": channel, "method": method, "k": k, "reading": value,
                             "resolved": int(resolved),
                             "reading_low": max(0.0, (zero - yy.max() - 1.5) / scale),
                             "reading_high": (zero - yy.min() + 1.5) / scale})
    save_rows(output / f"figure{figure}_digitized.csv", rows)
    save_rows(output / f"figure{figure}_strokes.csv", strokes)


def quantum_reference(output):
    model = ScatteringModel("subotnikx")
    rows = []
    for k in np.arange(3, 30.001, 0.125):
        flux = quantum_channels(model, k, dx=0.006, incoming=1)
        refined = ""
        if k in MOMENTA:
            fine = quantum_channels(model, k, dx=0.003, incoming=1)
            refined = float(np.max(abs(fine - flux)))
            flux = fine
        rows.append({"k": k, **dict(zip(CHANNELS, flux)), "flux_error": abs(flux.sum() - 1),
                     "max_grid_difference": refined})
    save_rows(output / "quantum.csv", rows)


def verify_surfaces():
    model = TabulatedModelX()
    grid = np.linspace(-12.1, 12.1, 12001)[:, None] + 0.00037
    analytic = model.model.evaluate_batch(grid)
    spline = model.evaluate_batch(grid)
    errors = np.array([np.max(abs(a - b)) for a, b in zip(analytic, spline)])
    print("Maximum interpolation errors (energy, gradient, NAC):", errors)
    if np.any(errors > [1e-8, 1e-7, 5e-6]):
        raise ArithmeticError("Model X surface interpolation exceeds benchmark tolerances")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def wilson(k, n):
    z = 1.96
    p = k / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, center - half), min(1.0, center + half)


def compare(output, figure, quantum):
    published = read_rows(output / f"figure{figure}_digitized.csv")
    strokes = read_rows(output / f"figure{figure}_strokes.csv")
    reference = {(r["method"], float(r["k"]), r["channel"]): r for r in published}
    scattering = read_rows(output / "scattering.csv")
    phase = "standard" if figure == 2 else "shenvi"
    if any(row.get("phase", "standard") != phase for row in scattering):
        raise ValueError(f"Figure {figure} requires {phase} electronic phase.")
    if any(sum(int(row[ch]) for ch in CHANNELS) != int(row["n"]) for row in scattering):
        raise ValueError("Exit channel counts do not sum to the incoming ensemble size")
    rows = []
    for method, data in (("fssh", scattering), ("afssh", scattering), ("quantum", quantum)):
        for row in data:
            k = float(row["k"])
            if row.get("method", method) != method or k not in MOMENTA:
                continue
            for channel in PANELS:
                ref = reference.get((method, k, channel))
                if ref is None:
                    continue
                p = float(row[channel])
                q = float(ref["reading"])
                ref_lo, ref_hi = float(ref["reading_low"]), float(ref["reading_high"])
                if method == "quantum":
                    se = 0.0
                else:
                    n = int(row["n"])
                    p /= n
                    pooled = (n * p + 2000 * q) / (n + 2000)
                    se = np.sqrt(pooled * (1 - pooled) * (1 / n + 1 / 2000))
                inside = ref_lo - 1.96 * se <= p <= ref_hi + 1.96 * se
                rows.append({"method": method, "k": k, "channel": channel, "pyqed": p, "paper": q,
                             "difference": p - q, "pixel_low": ref_lo, "pixel_high": ref_hi,
                             "resolved": int(ref["resolved"]), "combined_se": se, "inside_band": int(inside)})
    save_rows(output / "comparison.csv", rows)
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4), sharex=True, constrained_layout=False)
    colors = {"afssh": "#b24b2b", "fssh": "#216783", "quantum": "#333333"}
    labels = {"afssh": "A-FSSH", "fssh": "FSSH", "quantum": "Quantum"}
    if figure == 3:
        labels.update(afssh="PC-A-FSSH", fssh="PC-FSSH")
    for ax, channel in zip(axes.flat, PANELS):
        for method in ("quantum", "fssh", "afssh"):
            color = colors[method]
            sel = {float(r["k"]): float(r["reading"]) for r in published
                   if r["channel"] == channel and r["method"] == method and int(r["resolved"])}
            if method == "quantum":
                ax.plot([float(r["k"]) for r in quantum], [float(r[channel]) for r in quantum],
                        color=color, lw=1.2, label="Quantum (Numerov)")
                pts = [k for k in MOMENTA if k in sel]
                ax.plot(pts, [sel[k] for k in pts], ls="none", marker="x", ms=3.2, mew=0.6,
                        color=color, label="Quantum (paper)")
                continue
            # Draw the visibly colored paper strokes, including steep sections.
            # Numeric comparisons below use the independently flagged readings.
            data = [r for r in strokes if r["channel"] == channel and r["method"] == method]
            ax.vlines([float(r["k"]) for r in data], [float(r["low"]) for r in data],
                      [float(r["high"]) for r in data], color=color, linewidth=1.1, alpha=0.85)
            ax.plot([], [], color=color, lw=1.35, ls="-" if method == "afssh" else "--",
                    label=f"{labels[method]} (paper)")
            data = [r for r in scattering if r["method"] == method]
            k = np.array([float(r["k"]) for r in data])
            count = np.array([int(r[channel]) for r in data])
            n = np.array([int(r["n"]) for r in data])
            p = count / n
            low, high = np.array([wilson(c, nn) for c, nn in zip(count, n)]).T
            ax.errorbar(k, p, yerr=np.maximum(0, [p - low, high - p]), color=color, lw=0.65,
                        fmt="o" if method == "afssh" else "s", ms=3, capsize=1.3,
                        mfc="white", mew=0.7, label=f"{labels[method]} (PyQED)")
        direction, state = channel.split("_")
        ax.set_title(("Reflection" if direction == "R" else "Transmission") + f", {state} state")
        ax.set(xlim=(2.5, 30.5), ylim=(-0.007, {"R_lower": 0.25, "R_middle": 0.3,
                                                "T_lower": 0.8, "T_upper": 0.2}[channel]))
    for ax in axes[-1]:
        ax.set_xlabel("Incident momentum (a.u.)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Branching probability")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(output / f"model_x_figure{figure}.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    for method in labels:
        selected = [r for r in rows if r["method"] == method and r["resolved"]]
        err = np.array([r["difference"] for r in selected])
        print(method, "readings", len(err), "RMSE", np.sqrt(np.mean(err**2)),
              "in band", sum(r["inside_band"] for r in selected))


def compare_phases(output, standard, quantum):
    """Hold the incident ensemble and quantum reference fixed when changing phase."""
    baseline = {(r["method"], float(r["k"])): r for r in read_rows(standard)}
    exact = {float(r["k"]): r for r in quantum}
    rows = []
    for row in read_rows(output / "scattering.csv"):
        method, k, n = row["method"], float(row["k"]), int(row["n"])
        old = baseline[method, k]
        if (row["phase"] != "shenvi" or old.get("phase", "standard") != "standard"
                or any(row[key] != old[key] for key in ("dt", "seed", "n"))):
            raise ValueError("Phase comparison needs matching incident ensembles and time steps.")
        for channel in CHANNELS:
            rows.append({"method": method, "k": k, "channel": channel, "n": n,
                         "standard": int(old[channel]) / n, "shenvi": int(row[channel]) / n,
                         "quantum": float(exact[k][channel])})
    save_rows(output / "phase_comparison.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.55), sharey=True, constrained_layout=False)
    curve = [r for r in quantum if float(r["k"]) >= 16]
    for ax, method, title in zip(axes, ("fssh", "afssh"), ("FSSH", "A-FSSH")):
        ax.plot([float(r["k"]) for r in curve], [float(r["T_lower"]) for r in curve],
                color="#242424", lw=1.35, label="Quantum (Numerov)")
        data = [r for r in rows if r["method"] == method and r["channel"] == "T_lower" and r["k"] >= 16]
        for key, label, color, marker in (("standard", "Standard phase", "#226881", "s"),
                                          ("shenvi", "Shenvi phase", "#b24b2b", "o")):
            p = np.array([r[key] for r in data])
            bounds = np.array([wilson(round(v * r["n"]), r["n"]) for v, r in zip(p, data)]).T
            ax.errorbar([r["k"] for r in data], p, yerr=np.maximum(0, [p - bounds[0], bounds[1] - p]),
                        fmt=marker, ms=4, color=color, mfc="white" if key == "standard" else color,
                        lw=0.8, capsize=1.4, mew=0.8, label=label)
            rmse = np.sqrt(np.mean((p - [r["quantum"] for r in data])**2))
            print(f"{title}, {label}, lower transmission k >= 16: RMSE {rmse:.6f} ({len(p)} momenta)")
        ax.set(title=title, xlabel="Incident momentum (a.u.)", xlim=(15.6, 30.4),
               xticks=np.arange(16, 31, 2), ylim=(0, 0.31))
    axes[0].set_ylabel("Lower-state transmission probability")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(output / "model_x_phase_interference.png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=int, choices=(2, 3), default=2)
    parser.add_argument("--output", type=Path, required=True, help="Scattering directory to read and plot in.")
    parser.add_argument("--paper", type=Path, help="Digitize the selected figure from the author PDF.")
    parser.add_argument("--quantum", type=Path, help="Use an existing converged Model X quantum table.")
    parser.add_argument("--standard", type=Path, help="Compare Fig. 3 with a standard-phase scattering CSV.")
    parser.add_argument("--references-only", action="store_true")
    parser.add_argument("--style", type=Path)
    args = parser.parse_args()
    if args.standard and args.figure != 3:
        parser.error("--standard compares the Shenvi calculation in Figure 3 with standard-phase data.")
    if args.style:
        plt.style.use(args.style)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.paper:
        digitize(args.paper, args.output, args.figure)
    quantum_path = args.quantum or args.output / "quantum.csv"
    if args.quantum is None and not quantum_path.exists():
        quantum_reference(args.output)
    verify_surfaces()
    if not args.references_only:
        quantum = read_rows(quantum_path)
        compare(args.output, args.figure, quantum)
        if args.standard:
            compare_phases(args.output, args.standard, quantum)


if __name__ == "__main__":
    main()
