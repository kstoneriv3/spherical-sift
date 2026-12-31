"""Tables and figures of the paper from the results of run.py. Figures go to data/figures.

python tables.py [ablation] [comparison] [layouts]

Intervals are 95% intervals from 10,000 bootstrap samples of the scenes."""

import sys
from itertools import permutations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import planes
from cruz_mota import NAMES
from methods import BUDGET
from scenes import ABLATION_SCENES, COMPARISON_SCENES, DATA, LAYOUT_SCENES

BANDS = np.arange(0, 91, 15)
PAIRS = {
    "comparison": {"rotation": 6, "translation 1/10": 3, "translation 3/10": 3},
    "layouts": {"rotation": 3, "translation 1/10": 2, "translation 3/10": 2},
}
STYLE = {  # color, marker, line
    "Ordinary SIFT": ("#c0392b", "s", "-"),
    "12 views (COLMAP)": ("#777777", "D", "-"),
    "Cruz-Mota et al.": ("#c98a2b", "v", "-"),
    "Six rotated panoramas": ("#5b4a8a", "^", "--"),
    "Ours": ("#1f6f8b", "o", "-"),
}
FONT = {"font.size": 8, "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix"}
plt.rcParams.update(FONT | {"pdf.fonttype": 42})


def load(experiment, scenes):
    """One dictionary per scene. Rows: latitude in the first and second picture, found, correct."""
    files = [DATA / "results" / experiment / f"{i}.npz" for i in scenes]
    missing = [f.stem for f in files if not f.exists()]
    if missing:
        sys.exit(f"No results for {experiment}, scenes {' '.join(missing)}. Run python run.py {experiment} first")
    return [dict(np.load(f)) for f in files]


def samples(count):
    """Bootstrap samples of the scenes."""
    return np.random.default_rng(3).integers(0, count, (10000, count))


def interval(values):
    return np.quantile(values, [0.025, 0.975], axis=0)


def table(title, head, rows):
    print(f"\n### {title}\n\n| " + " | ".join(head) + " |\n|---" + "|--:" * (len(head) - 1) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")


def save(figure, name):
    (DATA / "figures").mkdir(exist_ok=True)
    figure.savefig(DATA / "figures" / f"{name}.pdf")
    figure.savefig(DATA / "figures" / f"{name}.png", dpi=250)


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)


def ablation():
    """Table 1 and Appendix D. Near a pole: within 15 degrees of it in the second picture."""
    results = load("ablation", ABLATION_SCENES)
    counts = np.zeros((len(results), len(NAMES), 2, 2))  # scene, version, near a pole or not, keypoints and correct
    for i, result in enumerate(results):
        for j, name in enumerate(NAMES):
            x = result[f"rotation|{name}"]
            for k, rows in enumerate((x[:, 1] >= 75, x[:, 1] < 75)):
                counts[i, j, k] = rows.sum(), x[rows, 3].sum()

    def scores(c):
        return 100 * c[..., 1] / c[..., 0]

    score = scores(counts.sum(0))
    rows = [[*("•" if d == "1" else "" for d in n), *(f"{v:.1f}" for v in s)] for n, s in zip(NAMES[:8], score)]
    table("Appendix D", ["Samples", "Directions", "Orientation", "Near a pole", "Elsewhere"], rows)
    steps = (
        ("Cruz-Mota et al.", "000"),
        ("+ our samples", "100"),
        ("+ our directions", "110"),
        ("+ our orientation", "111"),
    )
    rows = [[title, *(f"{v:.0f}" for v in score[NAMES.index(n)])] for title, n in steps]
    table("Table 1: matching score (%)", ["", "Near a pole", "Elsewhere"], rows)

    def gain(score, step):
        """Mean gain of one modification over the six orders in which they can be made."""
        total = 0
        for order in permutations(range(3)):
            before = "".join("1" if order.index(k) < order.index(step) else "0" for k in range(3))
            after = before[:step] + "1" + before[step + 1 :]
            total = total + score[..., NAMES.index(after), :] - score[..., NAMES.index(before), :]
        return total / 6

    drawn = scores(counts[samples(len(results))].sum(1))
    rows = []
    for step, title in enumerate(("samples", "directions", "orientation")):
        low, high = interval(gain(drawn, step))
        rows.append([title, *(f"{g:.1f} [{a:.1f}, {b:.1f}]" for g, a, b in zip(gain(score, step), low, high))])
    for title, name in (("centred window alone", "centred"), ("whole orientation step", "111")):
        rows.append([title, *(f"{g:.1f}" for g in score[NAMES.index(name)] - score[NAMES.index("110")])])
    table("Gain of each modification, percentage points", ["", "Near a pole", "Elsewhere"], rows)


def by_latitude(results, kind, method):
    """Keypoints and correct matches per scene and band. A keypoint counts at its position closer to a pole."""
    out = np.zeros((len(results), len(BANDS) - 1, 2))
    for i, result in enumerate(results):
        x = result[f"{kind}|{method}"]
        band = np.minimum(x[:, :2].max(1) // 15, len(BANDS) - 2).astype(int)
        out[i] = np.column_stack([np.bincount(band, w, len(BANDS) - 1) for w in (np.ones(len(x)), x[:, 3])])
    return out


def curve(ax, counts, name):
    color, marker, line = STYLE[name]
    ours = name == "Ours"
    drawn = counts[samples(len(counts))].sum(1)
    x = BANDS[:-1] + 7.5
    low, high = interval(100 * drawn[..., 1] / np.maximum(drawn[..., 0], 1))
    ax.fill_between(x, low, high, color=color, alpha=0.13, lw=0)
    y = 100 * counts[..., 1].sum(0) / counts[..., 0].sum(0)
    width, size, order = (2.2, 4, 4) if ours else (1.4, 3.2, 3)
    ax.plot(x, y, color=color, marker=marker, ls=line, lw=width, ms=size, zorder=order, label=name)


def latitude_figure(results, kinds, methods, name, size, columns):
    figure, axes = plt.subplots(1, len(kinds), figsize=size, sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        for method in methods:
            curve(ax, by_latitude(results, kind, method), method)
        tidy(ax)
        ax.set(xlim=(0, 90), ylim=(0, 100), xticks=BANDS, xlabel="Latitude (degrees)")
        if len(kinds) > 1:
            title = {"rotation": "Rotation only"}.get(kind, kind.replace("translation", "Translation by"))
            ax.set_title(title, fontsize=8)
    axes[0, 0].set_ylabel("Keypoints matched correctly (%)")
    lines = axes[0, 0].get_legend_handles_labels()
    figure.legend(*lines, loc="lower center", ncol=columns, frameon=False, fontsize=7.4)
    figure.tight_layout(rect=(0, 0.09, 1, 1), pad=0.3)
    save(figure, name)


def per_100(results, experiment, kind, method):
    """Correct matches per 100 descriptors allowed, for each scene."""
    pairs = PAIRS[experiment][kind]
    return np.array([r[f"{kind}|{method}"][:, 3].sum() / pairs for r in results]) * 100 / BUDGET


def comparison():
    """Figure 4, Table 2 and Appendix G."""
    results, kinds = load("comparison", COMPARISON_SCENES), list(PAIRS["comparison"])
    main = ["Ordinary SIFT", "Cruz-Mota et al.", "Ours"]
    latitude_figure(results, ["rotation"], main, "rotation", (3.4, 2.6), 3)
    latitude_figure(results, kinds, list(STYLE), "all_methods", (6.9, 2.7), 5)
    score = {}
    for kind in kinds:
        for m in STYLE:
            c = by_latitude(results, kind, m).sum(0)
            score[kind, m] = 100 * c[:, 1] / c[:, 0]
        rows = [[m, *(f"{v:.1f}" for v in score[kind, m])] for m in STYLE]
        table(f"Matching score (%) by latitude, {kind}", ["", *(f"{a}-{a + 15}" for a in BANDS[:-1])], rows)
    for title, band in (("within 15 degrees of a pole", -1), ("within 15 degrees of the equator", 0)):
        rows = [[m, *(f"{score[k, m][band]:.0f}" for k in kinds)] for m in main]
        table(f"Table 2, {title}", ["", *kinds], rows)
    own = [m for m in STYLE if m != "Cruz-Mota et al."]
    value = {(m, k): per_100(results, "comparison", k, m) for m in own for k in kinds}
    earlier = {(m, k): per_100(results, "comparison", k, f"{m}, earlier search") for m in own for k in kinds}
    rows = [[m, *(f"{earlier[m, k].mean():.1f} → {value[m, k].mean():.1f}" for k in kinds)] for m in own]
    table("Appendix G: correct matches per 100 descriptors, earlier → new search", ["", *kinds], rows)
    rows = []
    for m in own[:-1]:
        differences = [value[m, k] - value["Ours", k] for k in kinds]
        limits = [interval(d[samples(len(d))].mean(1)) for d in differences]
        rows.append([m, *(f"{d.mean():.1f} [{a:.1f}, {b:.1f}]" for d, (a, b) in zip(differences, limits))])
    table("Difference to ours, new search", ["", *kinds], rows)


def layouts():
    """Appendices E and F."""
    results, kinds = load("layouts", LAYOUT_SCENES), list(PAIRS["layouts"])
    draw = samples(len(results))

    def values(name, kind="rotation"):
        return per_100(results, "layouts", kind, name)

    rows = []
    for scales in ("all scales", "one scale"):
        for title, name in (
            ("Ordinary SIFT", "copies 1"),
            ("12 perspective views", "COLMAP"),
            ("Sphere, histogram", "sphere histogram"),
            ("Sphere, sum (ours)", "sphere sum"),
        ):
            rows.append([f"{title}, {scales}", *(f"{values(f'{name}, {scales}', k).mean():.0f}" for k in kinds)])
    for name in ("single-scale version, one size", "single-scale version, five sizes"):
        rows.append([name, *(f"{values(name, k).mean():.0f}" for k in kinds)])
    table("Appendix F: correct matches per 100 descriptors", ["", *kinds], rows)

    counts, faces = (1, 2, 3, 4, 6, 12), (6, 12, 42, 162)
    names = [f"copies {n}" for n in counts] + [f"copies {n} offset" for n in counts[1:]]
    names += [f"views {n}" for n in faces] + ["COLMAP", "sphere histogram"]
    rows = [[n, *(f"{values(n + ', all scales', k).mean():.1f}" for k in kinds)] for n in names]
    table("Appendix E: correct matches per 100 descriptors, all scales", ["", *kinds], rows)

    figure, ax = plt.subplots(figsize=(3.3, 2.5))
    sphere = values("sphere histogram, all scales")
    ax.axhspan(*interval(sphere[draw].mean(1)), color="#1f6f8b", alpha=0.13, lw=0)
    ax.axhline(sphere.mean(), color="#1f6f8b", lw=2, label="On the sphere")
    for word, numbers, color, marker, label, layout in (
        ("copies", counts, "#5b4a8a", "^", "Rotated panoramas", planes.Copies),
        ("views", faces, "#777777", "D", "Perspective views", planes.polyhedron_views),
    ):
        x = [layout(n).stretch for n in numbers]
        v = [values(f"{word} {n}, all scales") for n in numbers]
        y = np.array([a.mean() for a in v])
        low, high = np.array([interval(a[draw].mean(1)) for a in v]).T
        ax.errorbar(x, y, [y - low, high - y], color=color, marker=marker, ms=4, lw=1.4, elinewidth=0.7, label=label)
        for a, b, n in zip(x, y, numbers):
            offset = (4, 5 if word == "copies" else -10)
            ax.annotate(str(n), (a, b), xytext=offset, textcoords="offset points", fontsize=7, color=color)
    x = [planes.Copies(n).stretch for n in counts[1:]]
    y = [values(f"copies {n} offset, all scales").mean() for n in counts[1:]]
    ax.plot(x, y, color="#5b4a8a", ls=":", marker="^", mfc="w", ms=4, lw=1.2, label="Rotated, half a step off")
    ax.set_xscale("log")
    ax.set_xticks([7.5, 15, 30, 60, 90], ["7.5", "15", "30", "60", "90"])
    ax.minorticks_off()
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(ylim=(20, 80), ylabel="Correct per 100 descriptors")
    ax.set_xlabel("Largest distance from the unstretched line or centre (degrees)")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    figure.tight_layout(pad=0.3)
    save(figure, "layouts")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("ablation", "comparison", "layouts"):
        {"ablation": ablation, "comparison": comparison, "layouts": layouts}[name]()
