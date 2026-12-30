"""Demand-level classification (DECISIONS P5).

    uv run python scripts/evaluate_classification.py val test   # fit and predict classes (slow)
    uv run python scripts/evaluate_classification.py report     # metrics, tables and figures from those

Predicted classes are stored in reports/classification/classes_{split}.parquet. Regression point forecasts are
read from reports/predictions/{split}/ when present, else computed here with the same model and seed.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from erdf import classify as C  # noqa: E402
from erdf.data import load_hourly  # noqa: E402
from erdf.models import MODELS, make_model  # noqa: E402
from erdf.targets import HOURS, WINDOWS, fit_frame, target_index, window_origins  # noqa: E402

OUT, FIG = ROOT / "reports" / "classification", ROOT / "reports" / "figures" / "classification"
TARGETS = [("hour", h) for h in HOURS] + [("window", w) for w in WINDOWS]
SEEDS = {"xgboost": range(5), "lstm": range(5), "clf_xgboost": range(5)}
BASE = "base_calendar"


def index_of(data: pd.DataFrame, split: str, kind: str, k: int) -> pd.DatetimeIndex:
    return target_index(data, split) if kind == "hour" else window_origins(data, split, k)


def saved_mean(split: str, name: str, kind: str, k: int, seed: int, index) -> np.ndarray | None:
    path = ROOT / "reports" / "predictions" / split / f"{name}_{kind}_seed{seed}.parquet"
    if not path.exists():
        return None
    f = pd.read_parquet(path)
    mean = f[f["k"] == k].set_index("target" if kind == "hour" else "origin")["mean"].reindex(index)
    return None if mean.isna().any() else mean.to_numpy()


def predict(split: str) -> None:
    data = load_hourly()
    train = fit_frame(data, split)
    frames, reused, max_diff = [], 0, {}

    def add(kind, k, method, seed, pred):
        idx = index_of(data, split, kind, k)
        true = C.label(C.target_values(data["y"], idx, kind, k), C.thresholds(train["y"], kind, k))
        frames.append(pd.DataFrame({"kind": kind, "k": k, "method": method, "seed": seed, "time": idx,
                                    "true": true.astype("int8"), "pred": np.asarray(pred, "int8")}))

    for name in MODELS:
        for seed in SEEDS.get(name, [0]):
            t0 = time.perf_counter()
            model = make_model(name, **({"seed": seed} if name in SEEDS else {})).fit(train)
            for kind, k in TARGETS:
                idx, thr = index_of(data, split, kind, k), C.thresholds(train["y"], kind, k)
                own = (model.predict if kind == "hour" else model.predict_window)(data, idx, k)["mean"].to_numpy()
                mean = saved_mean(split, name, kind, k, seed, idx)
                if mean is None:
                    mean = own
                else:
                    reused += 1
                    max_diff[name] = max(max_diff.get(name, 0.0), float(np.abs(mean - own).max()))
                add(kind, k, f"{name}:point", seed, C.label(mean, thr))
                if hasattr(model, "exceed_proba"):
                    add(kind, k, f"{name}:proba", seed, C.class_proba(model, data, idx, k, thr, kind).argmax(1))
            print(f"{split} {name} seed {seed}: {time.perf_counter() - t0:.0f} s", flush=True)

    for kind, k in TARGETS:
        idx = index_of(data, split, kind, k)
        for name, pred in C.baseline_classes(train, data, idx, kind, k).items():
            add(kind, k, f"base_{name}", 0, pred)
        for algo in ("logreg", "xgboost"):
            for seed in SEEDS.get(f"clf_{algo}", [0]):
                clf = C.DedicatedClassifier(algo, kind, k, seed=seed).fit(train)
                add(kind, k, f"clf_{algo}", seed, clf.predict(data, idx))
        print(f"{split} dedicated/baselines {kind} {k} done", flush=True)

    pd.concat(frames, ignore_index=True).to_parquet(OUT / f"classes_{split}.parquet", index=False)
    print(f"{split}: reused {reused} saved regression forecasts; max |saved - refitted| mean: {max_diff}")


# --------------------------------------------------------------------------- report

def family(method: str) -> str:
    if method.startswith("base_"):
        return "baseline"
    if method.startswith("clf_"):
        return "dedicated"
    return "derived_" + method.split(":")[1]


def evaluate(split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    preds = pd.read_parquet(OUT / f"classes_{split}.parquet")
    rows, cms = [], []
    for (kind, k), t in preds.groupby(["kind", "k"], sort=False):
        by_method = {m: [s for _, s in g.groupby("seed")] for m, g in t.groupby("method", sort=False)}
        base = by_method[BASE][0]
        index, true = pd.DatetimeIndex(base["time"]), base["true"].to_numpy(int)
        block = 168 if kind == "hour" else max(168, 2 * k)
        for method, seeds in by_method.items():
            values = []
            for s in seeds:
                assert np.array_equal(s["true"].to_numpy(), true)
                cm = C.confusion(s["true"], s["pred"])
                values.append(C.scores(cm))
                share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
                cms += [{"split": split, "kind": kind, "k": k, "method": method, "seed": s["seed"].iat[0],
                         "true": C.CLASSES[i], "pred": C.CLASSES[j], "count": cm[i, j], "row_share": share[i, j]}
                        for i in range(3) for j in range(3)]
            v = pd.DataFrame(values).astype(float)
            gain, lo, hi = C.macro_f1_gain_ci(index, true, [s["pred"].to_numpy(int) for s in seeds],
                                              base["pred"].to_numpy(int), block=block)
            rows.append({"split": split, "kind": kind, "k": k, "method": method, "family": family(method),
                         "n_seeds": len(seeds), "n": len(true), **v.mean().to_dict(),
                         **v.std().add_suffix("_sd").to_dict(), "macro_f1_gain": gain, "gain_lo95": lo,
                         "gain_hi95": hi})
    metrics, confusions = pd.DataFrame(rows), pd.DataFrame(cms)
    metrics.to_csv(OUT / f"metrics_{split}.csv", index=False, float_format="%.5f")
    confusions.to_csv(OUT / f"confusion_{split}.csv", index=False, float_format="%.5f")
    return metrics, confusions


def distributions(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    thr_rows, dist_rows = [], []
    for split in ("val", "test"):
        train = fit_frame(data, split)
        fit_range = f"{train.index[0]:%Y-%m-%d} to {train.index[-1]:%Y-%m-%d}"
        for kind, k in TARGETS:
            thr = C.thresholds(train["y"], kind, k)
            # pooled over all origins, so every hourly horizon has the same thresholds and fit distribution
            thr_rows.append({"evaluated_on": split, "kind": kind, "k": k, "q25": thr[0], "q75": thr[1],
                             "fit_range": fit_range})
            fit_values = train["y"].rolling(k if kind == "window" else 1).sum().dropna().to_numpy()
            eval_values = C.target_values(data["y"], index_of(data, split, kind, k), kind, k)
            for part, period, values in (("fit", fit_range, fit_values), ("evaluation", split, eval_values)):
                n = np.bincount(C.label(values, thr), minlength=3)
                dist_rows.append({"evaluated_on": split, "part": part, "period": period, "kind": kind, "k": k,
                                  "n": int(n.sum()), **{f"share_{c}": n[i] / n.sum() for i, c in enumerate(C.CLASSES)}})
    thr, dist = pd.DataFrame(thr_rows), pd.DataFrame(dist_rows)
    thr.to_csv(OUT / "thresholds.csv", index=False)
    dist.to_csv(OUT / "class_distribution.csv", index=False, float_format="%.5f")
    return thr, dist


def target_name(kind: str, k: int) -> str:
    return f"h={k}" if kind == "hour" else f"W={k}"


def selected(val: pd.DataFrame, kind: str, k: int, fam: str) -> str:
    """Best method of a family for a target by validation macro F1 (derived = point and proba together)."""
    v = val[(val.kind == kind) & (val.k == k) & val.family.str.startswith(fam)]
    return v.loc[v.macro_f1.idxmax(), "method"]


def md_table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows]])


def comparison(val: pd.DataFrame, test: pd.DataFrame) -> None:
    out = ["# Demand-level classification: comparison", "",
           "Generated by `scripts/evaluate_classification.py report`. Classes measure *expected load*, not surges.",
           "Test (2017) is **exploratory**. Macro F1 gain = method minus calendar mode, 95 % paired block-bootstrap",
           "CI. ± = sd over seeds 0–4. 'Best' methods are chosen per target on 2016 macro F1, so their validation",
           "gains are optimistic; the same choice is carried to 2017."]
    for title, kind, ks in (("Hourly targets (single future hour)", "hour", HOURS),
                            ("Cumulative windows (total over the next W hours)", "window", WINDOWS)):
        out += ["", f"## {title}"]
        for split, m in (("validation 2016", val), ("test 2017 (exploratory)", test)):
            rows = []
            for k in ks:
                for role, method in (("best derived", selected(val, kind, k, "derived")),
                                     ("best dedicated", selected(val, kind, k, "dedicated")),
                                     ("calendar mode", BASE), ("seasonal naive", "base_seasonal_naive"),
                                     ("majority", "base_majority")):
                    r = m[(m.kind == kind) & (m.k == k) & (m.method == method)].iloc[0]
                    sd = f" ± {r.macro_f1_sd:.3f}" if r.n_seeds > 1 else ""
                    gain = "–" if method == BASE else (f"{r.macro_f1_gain:+.3f} [{r.gain_lo95:+.3f}, "
                                                        f"{r.gain_hi95:+.3f}]")
                    rows.append([target_name(kind, k), role, f"`{method}`", f"{r.macro_f1:.3f}{sd}", gain,
                                 f"{r.balanced_accuracy:.3f}", f"{r.accuracy:.3f}", f"{r.weighted_f1:.3f}",
                                 f"{r.f1_Low:.2f} / {r.f1_Moderate:.2f} / {r.f1_High:.2f}"])
            out += ["", f"### {split}", "",
                    md_table(["Target", "Role", "Method", "Macro F1", "Gain over calendar [95 % CI]",
                              "Balanced acc.", "Accuracy", "Weighted F1", "F1 Low / Mod / High"], rows)]
        out += ["", "### Macro F1, all methods (validation 2016 / test 2017)", ""]
        rows = []
        for method in val.method.unique():
            cells = [f"`{method}`"]
            for k in ks:
                a, b = (m[(m.kind == kind) & (m.k == k) & (m.method == method)].macro_f1.iloc[0]
                        for m in (val, test))
                cells.append(f"{a:.3f} / {b:.3f}")
            rows.append(cells)
        out.append(md_table(["Method", *[target_name(kind, k) for k in ks]], rows))
    (OUT / "comparison.md").write_text("\n".join(out) + "\n")


INK, SURFACE = "#0b0b0b", "#fcfcfb"
BLUES = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#3987e5", "#0d366b"])


def heatmap(ax, values: np.ndarray, vmin: float, vmax: float, text: list[list[str]]) -> None:
    ax.imshow(values, cmap=BLUES, vmin=vmin, vmax=vmax, aspect="auto")
    for i, j in np.ndindex(values.shape):
        dark = (values[i, j] - vmin) / (vmax - vmin) > 0.45
        ax.text(j, i, text[i][j], ha="center", va="center", fontsize=7, color="white" if dark else INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def figures(val, test, cms: dict[str, pd.DataFrame], dist: pd.DataFrame) -> None:
    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "text.color": INK, "font.size": 9})
    for split, m in (("val", val), ("test", test)):
        title = "validation 2016" if split == "val" else "test 2017, exploratory"
        for kind, k in (("hour", 1), ("window", 24)):
            fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
            panels = (("Best derived", selected(val, kind, k, "derived")),
                      ("Best dedicated", selected(val, kind, k, "dedicated")), ("Baseline", BASE))
            for ax, (role, method) in zip(axes, panels):
                c = cms[split]
                c = c[(c.kind == kind) & (c.k == k) & (c.method == method)]
                g = c.groupby(["true", "pred"])[["count", "row_share"]].mean()
                grid = [[g.loc[(a, b)] for b in C.CLASSES] for a in C.CLASSES]
                heatmap(ax, np.array([[x["row_share"] for x in r] for r in grid]), 0, 1,
                        [[f"{x['row_share']:.0%}\n{x['count']:.0f}" for x in r] for r in grid])
                ax.set_title(f"{role}: {method}", fontsize=9)
                ax.set_xticks(range(3), C.CLASSES)
                ax.set_yticks(range(3), C.CLASSES)
                ax.set_xlabel("predicted")
            axes[0].set_ylabel("true")
            fig.suptitle(f"Confusion, {target_name(kind, k)}, {title} (row share and count; mean over seeds)")
            fig.savefig(FIG / f"confusion_{split}_{kind}{k}.png", dpi=160)
            plt.close(fig)

        methods = list(m.method.unique())
        grid = np.array([[m[(m.method == me) & (m.kind == kd) & (m.k == k)].macro_f1.iloc[0] for kd, k in TARGETS]
                         for me in methods])
        keep = [i for i, me in enumerate(methods) if me != "base_majority"]  # ~0.2, would flatten the scale
        fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
        heatmap(ax, grid[keep], grid[keep].min(), grid[keep].max(), [[f"{v:.3f}" for v in r] for r in grid[keep]])
        ax.set_xticks(range(len(TARGETS)), [target_name(*t) for t in TARGETS])
        ax.set_yticks(range(len(keep)), [methods[i] for i in keep])
        ax.axvline(len(HOURS) - 0.5, color=SURFACE, lw=5)
        ax.set_title(f"Macro F1 by target and method, {title}\nh = single future hour | W = cumulative window "
                     "(majority class omitted)", fontsize=9)
        fig.savefig(FIG / f"macro_f1_{split}.png", dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 5, figsize=(12, 3.4), sharey=True, layout="constrained")
    bars = [("fit\n14–15", "val", "fit"), ("2016", "val", "evaluation"), ("fit\n14–16", "test", "fit"),
            ("2017", "test", "evaluation")]
    for ax, (kind, k) in zip(axes, [("hour", 1), *[("window", w) for w in WINDOWS]]):
        bottom = np.zeros(len(bars))
        for c, color, ink in zip(C.CLASSES, ("#86b6ef", "#2a78d6", "#0d366b"), (INK, "white", "white")):
            v = np.array([dist[(dist.evaluated_on == s) & (dist.part == p) & (dist.kind == kind)
                               & (dist.k == k)][f"share_{c}"].iloc[0] for _, s, p in bars])
            ax.bar(range(len(bars)), v, bottom=bottom, color=color, width=0.7, edgecolor=SURFACE, lw=1.5, label=c)
            for i, x in enumerate(v):
                if x >= 0.03:  # no room inside thinner segments
                    ax.text(i, bottom[i] + x / 2, f"{x:.0%}", ha="center", va="center", fontsize=7, color=ink)
            bottom += v
        ax.set_title("single hour (any h)" if kind == "hour" else f"window W={k}", fontsize=9)
        ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_yticks([])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("Class shares drift towards High as volume grows (thresholds fixed on each fitting period)")
    fig.savefig(FIG / "class_distribution.png", dpi=160)
    plt.close(fig)


def report() -> None:
    _, dist = distributions(load_hourly())
    (val, cm_val), (test, cm_test) = evaluate("val"), evaluate("test")
    comparison(val, test)
    figures(val, test, {"val": cm_val, "test": cm_test}, dist)
    print((OUT / "comparison.md").read_text())


if __name__ == "__main__":
    stages = sys.argv[1:] or ["val", "test", "report"]
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    for stage in stages:
        if stage == "report":
            report()
        elif stage in ("val", "test"):
            predict(stage)
        else:
            sys.exit(__doc__)
