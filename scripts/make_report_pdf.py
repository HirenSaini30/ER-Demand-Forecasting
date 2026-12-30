"""Build ER_Demand_Forecasting_Report.pdf in the project root from existing measured results.

Run from the project root (reportlab is deliberately not a project dependency):
    uv run --with reportlab python scripts/make_report_pdf.py
    uv run --with reportlab python scripts/make_report_pdf.py --time-training   # re-measure fit times

No experiments are run. The one measurement this script can make is a single timed fit per model through
scripts/train.py (2014-2016, artifacts written to a temp dir), stored in reports/training_time.csv; it is made
only when that file is missing or --time-training is given.

Surge numbers are read from reports/surge/model_metrics_surge_test.csv: the 2017 test rows (trailing definition,
h1 and W24) copied from the research repository's results/audit/model_metrics_surge.csv.
"""
from __future__ import annotations

import contextlib
import io
import os
import re
import sys
import tempfile
from html import escape
from pathlib import Path

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, LongTable,
                                NextPageTemplate, PageBreak, PageTemplate, Paragraph, Preformatted, Spacer,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = ROOT / "ER_Demand_Forecasting_Report.pdf"
TIMES = REPORTS / "training_time.csv"
DISCLAIMER = "Research-informed prototype — not clinically validated."

MODELS = {"seasonal_naive": "Seasonal naive", "how_mean": "Hour-of-week mean", "profile_level": "ProfileLevel",
          "offset_glm": "OffsetGLM", "poisson_glm": "Poisson GLM", "negbin_glm": "NB GLM", "sarima": "SARIMA",
          "xgboost": "XGBoost", "lstm": "LSTM"}
HOURLY = [("hour", k) for k in (1, 4, 6, 12, 24)]
WINDOW = [("window", k) for k in (4, 6, 12, 24)]
TARGETS = HOURLY + WINDOW
CLASSES = ["Low", "Moderate", "High"]

# --- styles ----------------------------------------------------------------------------------------------------
_FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"  # DejaVu: has ≈ − → σ ²
for _n, _f in (("Sans", "DejaVuSans"), ("Sans-B", "DejaVuSans-Bold"), ("Sans-I", "DejaVuSans-Oblique"),
               ("Sans-BI", "DejaVuSans-BoldOblique"), ("Mono", "DejaVuSansMono")):
    pdfmetrics.registerFont(TTFont(_n, _FONTS / f"{_f}.ttf"))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-B", italic="Sans-I", boldItalic="Sans-BI")
NAVY = colors.HexColor("#17365d")


def style(name: str, size: float, font: str = "Sans", **kw) -> ParagraphStyle:
    return ParagraphStyle(name, fontName=font, fontSize=size, leading=kw.pop("leading", size * 1.38), **kw)


BODY = style("body", 9, spaceAfter=5)
SMALL = style("small", 7.5, spaceAfter=4, textColor=colors.HexColor("#444444"))
H1 = style("h1", 15, "Sans-B", textColor=NAVY, spaceBefore=4, spaceAfter=8, keepWithNext=1)
H2 = style("h2", 11.5, "Sans-B", textColor=NAVY, spaceBefore=8, spaceAfter=5, keepWithNext=1)
H3 = style("h3", 9.5, "Sans-B", spaceBefore=6, spaceAfter=3, keepWithNext=1)
BULLET = style("bullet", 9, leftIndent=14, bulletIndent=3, spaceAfter=3)
SUBBULLET = style("sub", 9, leftIndent=26, bulletIndent=16, spaceAfter=3)
QUOTE = style("quote", 9, leftIndent=10, rightIndent=10, spaceAfter=6, backColor=colors.HexColor("#fff4d6"),
              borderPadding=5)
CODE = style("code", 7.3, "Mono", leftIndent=6, spaceAfter=6, backColor=colors.HexColor("#f2f2f2"), borderPadding=4)
PW, LW = A4[0] - 72, landscape(A4)[0] - 72  # usable widths, 36 pt margins


def P(text: str, st: ParagraphStyle = BODY) -> Paragraph:
    return Paragraph(text, st)


def table(rows: list[list[str]], width: float = PW, size: float = 7.5, bold: set = frozenset(),
          left: int = 1) -> LongTable:
    """Full-width table. Columns get at least their longest word, the rest is shared by text length."""
    rows = [[str(c) for c in r] for r in rows]
    pad = 3
    plain = [[re.sub(r"<[^>]+>", "", c).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
              for c in r] for r in rows]
    n = len(rows[0])
    need, want = [], []
    for j in range(n):
        col = [(r[j], i) for i, r in enumerate(plain)]

        def w(s: str, i: int, j: int = j) -> float:
            return pdfmetrics.stringWidth(s, "Sans-B" if i == 0 or (i, j) in bold else "Sans", size)

        need.append(max(w(word, i) for s, i in col for word in (s.split() or [""])) + 2 * pad + 0.5)
        want.append(min(max(w(s, i) for s, i in col) + 2 * pad + 0.5, width * 0.45))
    assert sum(need) <= width, f"table cannot fit: {sum(need):.0f} > {width:.0f} pt, header {plain[0]}"
    extra = [max(b - a, 0) for a, b in zip(need, want)]
    spare = width - sum(need)
    widths = [a + spare * (e / sum(extra) if sum(extra) else 1 / n) for a, e in zip(need, extra)]
    cells = []
    for i, r in enumerate(rows):
        line = []
        for j, c in enumerate(r):
            font = "Sans-B" if i == 0 or (i, j) in bold else "Sans"
            st = style("c", size, font, leading=size * 1.25, alignment=0 if j < left else 2,
                       textColor=colors.white if i == 0 else colors.black)
            line.append(Paragraph(c, st))
        cells.append(line)
    t = LongTable(cells, colWidths=widths, repeatRows=1, spaceBefore=2, spaceAfter=8)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f7")]),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, NAVY), ("LEFTPADDING", (0, 0), (-1, -1), pad),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad), ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    return t


def image(path: Path, width: float, max_height: float) -> Image:
    w, h = ImageReader(str(path)).getSize()
    k = min(width / w, max_height / h)
    return Image(str(path), width=w * k, height=h * k)


def page(canvas, doc) -> None:
    w, _ = canvas._pagesize
    canvas.saveState()
    canvas.setFont("Sans", 7)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(36, 20, DISCLAIMER)
    canvas.drawRightString(w - 36, 20, f"Page {doc.page}")
    canvas.restoreState()


def turn(kind: str) -> list:
    return [NextPageTemplate(kind), PageBreak()]


# --- data ------------------------------------------------------------------------------------------------------
def read(rel: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / rel)


def training_times(remeasure: bool) -> pd.DataFrame:
    if remeasure or not TIMES.exists():
        sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
        import train  # the project's own training code path

        buf, load0 = io.StringIO(), os.getloadavg()[0]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(buf):
            train.main(list(train.MODELS), Path(tmp))  # never touches artifacts/
        fits = {m: float(s) for m, s in re.findall(r"^(\w+)\s+fit\s+([\d.]+) s", buf.getvalue(), re.M)}
        assert set(fits) == set(MODELS), buf.getvalue()
        pd.DataFrame({"model": list(fits), "fit_seconds": list(fits.values()), "fit_range": "2014-01-01..2016-12-31",
                      "runs": 1, "hardware": "Apple M4 Pro", "device": train.device(),
                      "load_avg_start": round(load0, 1)}).to_csv(TIMES, index=False)
    return pd.read_csv(TIMES).set_index("model")


def tname(kind: str, k: int) -> str:
    return f"h = {k}" if kind == "hour" else f"Next {k} h"


def mname(m: str) -> str:
    if m.startswith(("base_", "clf_")):
        return {"base_majority": "Baseline: majority class", "base_calendar": "Baseline: calendar",
                "base_seasonal_naive": "Baseline: last week's class", "clf_logreg": "Classifier: logistic",
                "clf_xgboost": "Classifier: XGBoost"}[m]
    model, rule = m.split(":")
    return f"{MODELS[model]} ({'point' if rule == 'point' else 'prob.'})"


reg = {s: read(f"reports/regression/comparison_{s}.csv").set_index(["kind", "k", "model"]) for s in ("val", "test")}
cls = {s: read(f"reports/classification/metrics_{s}.csv") for s in ("val", "test")}
for s in reg:
    assert len(reg[s]) == len(MODELS) * len(TARGETS), f"incomplete regression table ({s})"
    assert len(cls[s]) == 22 * len(TARGETS), f"incomplete classification table ({s})"


def target_rows(df: pd.DataFrame, kind: str, k: int) -> pd.DataFrame:
    return df[(df.kind == kind) & (df.k == k)].set_index("method")


# classification: best method per target, chosen on 2016 macro F1
BEST = {t: target_rows(cls["val"], *t).query("family != 'baseline'").macro_f1.idxmax() for t in TARGETS}


def surge_rows(target: str) -> pd.DataFrame:
    a = read("reports/surge/model_metrics_surge_test.csv")
    return a[(a.split == "test") & (a.definition == "trailing") & (a.target == target)].set_index("model")


# --- sections --------------------------------------------------------------------------------------------------
def title_page(times: pd.DataFrame) -> list:
    return [Spacer(1, 170), P("ED Demand Forecasting", style("t", 28, "Sans-B", textColor=NAVY, alignment=1)),
            Spacer(1, 8), P("Performance report: hourly emergency department arrivals, 1–24 hours ahead",
                            style("s", 12, alignment=1)),
            Spacer(1, 40), P(f"<b>{DISCLAIMER}</b><br/>Not for operational or clinical decisions. Historical "
                             "2014–2017 data only; nothing here uses live hospital data.",
                             style("d", 11, alignment=1, backColor=colors.HexColor("#fff4d6"), borderPadding=10)),
            Spacer(1, 50),
            table([["Evidence label", "Meaning"],
                   ["2016 = validation", "The only year used to select models. Gains quoted for the selected "
                                         "method are therefore optimistic."],
                   ["2017 = exploratory", "The test year had already been inspected in earlier research. "
                                          "It is not a clean held-out test."]], PW, 8.5, left=2),
            Spacer(1, 20), P("Generated by <font name='Mono'>scripts/make_report_pdf.py</font> from the project's "
                             "result files.", style("g", 8, alignment=1))] + turn("P")


def executive_summary() -> list:
    v = reg["val"]
    rows = [["Task (2016 validation)", "Best model", "Best", "Strongest baseline"]]

    def fc(kind, k):
        sub = v.loc[(kind, k)]
        return sub.mae.idxmin(), sub.loc[sub.mae.idxmin()], sub.loc["how_mean"]

    for label, t in (("Single hour, h = 1", ("hour", 1)), ("Single hour, h = 24", ("hour", 24)),
                     ("Total, next 4 h", ("window", 4)), ("Total, next 6 h", ("window", 6)),
                     ("Total, next 12 h", ("window", 12)), ("Total, next 24 h", ("window", 24))):
        m, b, base = fc(*t)
        rows.append([label, MODELS[m], f"MAE {b.mae:.2f}, WAPE {b.wape:.1%}",
                     f"Hour-of-week mean: MAE {base.mae:.2f}, WAPE {base.wape:.1%}"])
    for label, t in (("Demand class, h = 1", ("hour", 1)), ("Demand class, next 4 h", ("window", 4)),
                     ("Demand class, next 6 h", ("window", 6)), ("Demand class, next 12 h", ("window", 12)),
                     ("Demand class, next 24 h", ("window", 24))):
        d = target_rows(cls["val"], *t)
        rows.append([label, mname(BEST[t]), f"macro F1 {d.macro_f1[BEST[t]]:.3f}",
                     f"Calendar: macro F1 {d.macro_f1['base_calendar']:.3f}"])
    for label, t, m in (("Surge, h = 1 (2017, exploratory)", "h1", "poisson_glm"),
                        ("Surge, next 24 h (2017, exploratory)", "W24", "profile_level_336")):
        d = surge_rows(t)
        name = "Poisson GLM" if m == "poisson_glm" else "ProfileLevel"
        assert m == d.loc[~d.is_reference_row].ar10_f1.drop("profile_level_336_nb").idxmax()
        c = d.loc["ref_calendar"]
        rows.append([label, name, f"F1 {d.ar10_f1[m]:.3f}, precision {d.ar10_precision[m]:.2f}",
                     f"Calendar only: F1 {c.ar10_f1:.3f}, precision {c.ar10_precision:.2f}"])
    w, h = v.loc[("window", 24)], v.loc[("hour", 1)]
    p, b = w.loc["profile_level"], w.loc["how_mean"]
    t17 = reg["test"].loc[("window", 24)]
    f1 = [target_rows(cls["val"], "window", k).macro_f1[BEST[("window", k)]] for k in (4, 6, 12)]
    bullets = [
        f"<b>24-hour total:</b> mean absolute error ≈ {p.mae:.0f} arrivals (WAPE ≈ {p.wape:.0%}), against ≈ "
        f"{b.mae:.0f} for the 4-week hour-of-week mean. In 2017 (exploratory): {t17.mae['profile_level']:.1f} "
        f"against {t17.mae['how_mean']:.1f}.",
        f"<b>Single hours</b> are near the Poisson noise floor: MAE ≈ {h.mae['profile_level']:.1f} arrivals "
        f"(WAPE ≈ {h.wape['profile_level']:.0%}), R² ≈ {h.r2['profile_level']:.2f}. The learned models are tied "
        "with ProfileLevel; the nominal hourly “winner” leads by about 0.001 MAE, which is not a real difference.",
        f"<b>Demand classes are useful for 4–12-hour windows</b> (macro F1 {min(f1):.2f}–{max(f1):.2f}); modest "
        "for single hours; not useful for 24-hour totals, where volume growth puts most windows in “High”. "
        "A class means expected load, not an unexpected surge.",
        "<b>Unexpected surges are not reliably predictable:</b> roughly 4 in 5 alerts are false.",
        "<b>Practical choice:</b> ProfileLevel (hour-of-week profile × recent two-week level): best or tied "
        "everywhere and the fastest to run.",
    ]
    return ([P("1. Executive performance summary", H1),
             P("2016 is the <b>validation</b> year (used for selection). 2017 is <b>exploratory</b>. MAE = mean "
               "absolute error in arrivals; WAPE = total absolute error ÷ total arrivals; macro F1 = average F1 "
               "of the Low, Moderate and High classes (1 is perfect)."),
             table(rows, PW, 7.5, left=4)]
            + [Paragraph(x, BULLET, bulletText="•") for x in bullets]
            + [P("Surge rows use a 10 % alert rate. The calendar-only reference realises a higher alert rate on "
                 "2017 than the models, so compare precision and F1 with that in mind (section 4).", SMALL)])


def regression(times: pd.DataFrame) -> list:
    v, t = reg["val"], reg["test"]
    out = turn("L") + [P("2. Numerical demand forecasting", H1),
                       P("All 9 models on every target. 2016 validation (fit 2014–15). XGBoost and LSTM are means "
                         "over seeds 0–4. Bold = lowest MAE in the column (differences of a few thousandths are "
                         "ties). “h = k” is the single hour k hours after the origin; “Next W h” is the total.")]

    def metric_table(title, targets):
        head = ["Model"] + [f"{tname(*x)} {m}" for x in targets for m in ("MAE", "RMSE", "WAPE", "R²")]
        rows, bold = [head], set()
        for i, (m, label) in enumerate(MODELS.items(), 1):
            r = [label]
            for j, x in enumerate(targets):
                q = v.loc[(*x, m)]
                r += [f"{q.mae:.3f}", f"{q.rmse:.2f}", f"{q.wape:.1%}", f"{q.r2:.2f}"]
                if m == v.loc[x].mae.idxmin():
                    bold.add((i, 1 + 4 * j))
            rows.append(r)
        return [KeepTogether([P(title, H2), table(rows, LW, 6.4 if len(targets) > 4 else 7, bold)])]

    out += metric_table("2.1 Single hours — 2016 validation", HOURLY)
    out += metric_table("2.2 Cumulative totals — 2016 validation", WINDOW)

    rows = [["Model"] + [tname(*x) for x in TARGETS]]
    for m, label in MODELS.items():
        rows.append([label] + [f"{v.improvement_vs_baseline[(*x, m)]:+.1%}" for x in TARGETS])
    out += [KeepTogether([P("2.3 MAE improvement over the strongest baseline (hour-of-week mean), 2016", H2),
                          table(rows, LW, 7.5),
                          P("Positive = lower error than the baseline.", SMALL)])]

    rows = [["Model", "Training time, s (one fit)", "Latency median, ms", "Latency p95, ms"]]
    lat = read("reports/regression/latency.csv").set_index("model")
    for m, label in MODELS.items():
        fit = times.fit_seconds[m]
        rows.append([label, "&lt; 0.1" if fit < 0.1 else f"{fit:.1f}", f"{lat.latency_median_ms[m]:.1f}",
                     f"{lat.latency_p95_ms[m]:.1f}"])
    first = times.iloc[0]
    out += [KeepTogether([
        P("2.4 Training time and inference latency", H2), table(rows, LW * 0.7, 8),
        P(f"<b>Training time:</b> measured once per model (single run, no repeats) through the "
          f"<font name='Mono'>scripts/train.py</font> code path, fit on 2014–2016, on an Apple M4 Pro (device "
          f"{first.device}, load average {first.load_avg_start} at start). Indicative only. <b>Latency:</b> one "
          f"forecast origin producing every hour and window, {int(lat.calls.iloc[0])} calls, CPU inference, Apple "
          "M4 Pro (reports/regression/latency.csv).", SMALL)])]

    rows = [["Model"] + [f"{tname(*x)}" for x in TARGETS]]
    for metric, fmt, title in (("mae", "{:.3f}", "MAE"), ("wape", "{:.1%}", "WAPE")):
        r2 = [["Model"] + [tname(*x) for x in TARGETS]]
        bold = set()
        for i, (m, label) in enumerate(MODELS.items(), 1):
            r2.append([label] + [fmt.format(t[metric][(*x, m)]) for x in TARGETS])
            bold |= {(i, j) for j, x in enumerate(TARGETS, 1) if m == t.loc[x][metric].idxmin()}
        out += [KeepTogether([P(f"2.5 2017 (exploratory, fit 2014–16) — {title}", H2), table(r2, LW, 7.2, bold)])]
    return out


def classification() -> list:
    v, t = cls["val"], cls["test"]
    out = turn("P") + [P("3. Demand-level classification", H1),
                       P("Each target is Low below the 25th percentile of its training distribution, High above "
                         "the 75th, otherwise Moderate (ties count as Moderate). Classes describe <b>expected "
                         "load</b>, not unexpected surges. “point” bins the forecast mean; “prob.” takes the most "
                         "probable class. Seasonal naive has no probability rule.")]
    th = read("reports/classification/thresholds.csv")
    dist = read("reports/classification/class_distribution.csv")
    rows = [["Target", "q25 / q75 (fit 2014–15)", "Fit L/M/H %", "2016 L/M/H %", "q25 / q75 (fit 2014–16)",
             "Fit L/M/H %", "2017 L/M/H %"]]
    for kind, k in TARGETS:
        r = [tname(kind, k)]
        for split in ("val", "test"):
            q = th[(th.evaluated_on == split) & (th.kind == kind) & (th.k == k)].iloc[0]
            r.append(f"{q.q25:g} / {q.q75:g}")
            for part in ("fit", "evaluation"):
                d = dist[(dist.evaluated_on == split) & (dist.kind == kind) & (dist.k == k) & (dist.part == part)]
                assert len(d) == 1
                r.append(" / ".join(f"{100 * d.iloc[0][f'share_{c}']:.0f}" for c in CLASSES))
        rows.append(r)
    out += [P("3.1 Thresholds and class distribution", H2), table(rows, PW, 7)]

    rows = [["Target", "Best method (selected on 2016)", "Macro F1", "Calendar macro F1", "Gain [95 % CI]"]]
    for x in TARGETS:
        d = target_rows(v, *x)
        b = d.loc[BEST[x]]
        rows.append([tname(*x), mname(BEST[x]), f"{b.macro_f1:.3f}", f"{d.macro_f1['base_calendar']:.3f}",
                     f"{b.macro_f1_gain:+.3f} [{b.gain_lo95:+.3f}, {b.gain_hi95:+.3f}]"])
    out += [P("3.2 Best method per target and gain over the calendar baseline (2016)", H2),
            table(rows, PW, 7.5, left=2),
            P("CI: paired block bootstrap of the macro-F1 difference. Selection and reporting use the same year, "
              "so gains are optimistic.", SMALL)]

    rows = [["Target", "Method", "Class", "Precision", "Recall", "F1"]]
    for x in TARGETS:
        b = target_rows(v, *x).loc[BEST[x]]
        for i, c in enumerate(CLASSES):
            rows.append([tname(*x) if not i else "", mname(BEST[x]) if not i else "", c,
                         f"{b[f'precision_{c}']:.3f}", f"{b[f'recall_{c}']:.3f}", f"{b[f'f1_{c}']:.3f}"])
    out += [CondPageBreak(300), P("3.3 Per-class results of the best method (2016)", H2), table(rows, PW, 7, left=3)]

    out += [PageBreak(), P("3.4 Every method on every target — 2016 validation", H2),
            P("Bold = best macro F1. Gain = macro F1 minus the calendar baseline. XGBoost, LSTM and the XGBoost "
              "classifier are means over seeds 0–4.", SMALL)]
    cols = [("macro_precision", "Macro prec."), ("macro_recall", "Macro recall"), ("macro_f1", "Macro F1"),
            ("weighted_f1", "Wtd. F1"), ("accuracy", "Accur."), ("balanced_accuracy", "Bal. acc.")]
    for x in TARGETS:
        d = target_rows(v, *x).copy()
        for what in ("precision", "recall"):
            d[f"macro_{what}"] = d[[f"{what}_{c}" for c in CLASSES]].mean(axis=1)
        rows, bold = [["Method"] + [h for _, h in cols] + ["Gain"]], set()
        for i, (m, q) in enumerate(d.iterrows(), 1):
            gain = "—" if pd.isna(q.macro_f1_gain) else f"{q.macro_f1_gain:+.3f}"
            rows.append([mname(m)] + [f"{q[c]:.3f}" for c, _ in cols] + [gain])
            if m == BEST[x]:
                bold |= {(i, 0), (i, 3)}
        out.append(KeepTogether([P(f"Target: {tname(*x)}", H3), table(rows, PW, 6.8, bold)]))

    rows = [["Target", "Method (selected on 2016)", "Macro F1", "Bal. acc.", "Accur.", "Calendar macro F1",
             "Gain [95 % CI]"]]
    for x in TARGETS:
        d = target_rows(t, *x)
        b = d.loc[BEST[x]]
        rows.append([tname(*x), mname(BEST[x]), f"{b.macro_f1:.3f}", f"{b.balanced_accuracy:.3f}",
                     f"{b.accuracy:.3f}", f"{d.macro_f1['base_calendar']:.3f}",
                     f"{b.macro_f1_gain:+.3f} [{b.gain_lo95:+.3f}, {b.gain_hi95:+.3f}]"])
    out += [CondPageBreak(200), P("3.5 2017 (exploratory)", H2), table(rows, PW, 7, left=2)]
    return out


def surge() -> list:
    names = {"profile_level_336": "ProfileLevel", "offset_glm": "OffsetGLM", "poisson_glm": "Poisson GLM",
             "negbin_glm": "NB GLM", "sarima": "SARIMA", "xgboost": "XGBoost", "xgb_eps0": "XGBoost, level-corrected",
             "lstm": "LSTM", "xgb_quantile": "XGBoost quantile", "hour_of_week": "Hour-of-week mean",
             "xgb_clf": "Classifier (XGBoost)", "xgb_clf_nohist": "Classifier, no history",
             "ref_calendar": "Reference: calendar only"}
    out = turn("L") + [
        P("4. Unexpected surge detection (kept separate from demand classes)", H1),
        P("Results from the research repository, <b>2017, exploratory</b>. Primary definition: an hour (or 24-hour "
          "total) above the 95th percentile of its trailing 8-week history (same hour of day for single hours). "
          "Alerts: 10 % alert rate with the probability cut-off set on 2016; the realised 2017 alert rate differs "
          "by model and is shown. Models here are the research repository's implementations, not the artifacts "
          "of this project.")]
    for target, title, anchor in (("h1", "4.1 Single hour, h = 1", True), ("W24", "4.2 Next 24 h total", False)):
        d = surge_rows(target)
        base = d.base_rate_test.iloc[0]
        rows = [["Model", "Precision", "Recall", "F1", "False alarms / week", "ROC-AUC", "PR-AUC", "Alert rate"]]
        for m, label in names.items():
            q = d.loc[m]
            rows.append([label, f"{q.ar10_precision:.3f}", f"{q.ar10_recall:.3f}", f"{q.ar10_f1:.3f}",
                         f"{q.ar10_false_alarms_per_week:.1f}", f"{q.roc_auc:.3f}", f"{q.pr_auc:.3f}",
                         f"{q.ar10_alert_rate_test:.1%}"])
        if anchor:  # published in CONSOLIDATED_AUDIT §4
            rnd = ["≈ 0.052", "≈ 0.09", "≈ 0.066"]
        else:  # arithmetic for random alerts at rate a: precision = base rate, recall = a
            rnd = [f"{base:.3f}", "0.100", f"{2 * base * 0.1 / (base + 0.1):.3f}"]
        rows.append(["Reference: random alerting", *rnd, "—", "0.500", f"{base:.3f}", "≈ 10 %"])
        out.append(KeepTogether([P(f"{title} (surge base rate {base:.1%})", H2), table(rows, LW * 0.85, 7.3)]))
    out += [P("Random-alerting row: h = 1 values as published in the consolidated audit; next-24 h values are "
              "arithmetic from the base rate (precision = base rate, recall = alert rate).", SMALL),
            P("4.3 How to read this", H2)]
    points = [
        "<b>Roughly 4 in 5 alerts are false, or more</b> (precision 0.07–0.24 across the models above). "
        "The LSTM's higher "
        "24-hour precision comes with fewer alerts and about half the recall of ProfileLevel.",
        "<b>Much of the 24-hour “skill” is weekday pattern.</b> The calendar-only score reaches ROC-AUC 0.650 and "
        "out-recalls every forecasting model, but at about 23 % alerts, so recall is not rate-matched.",
        "<b>Point forecasts give F1 = 0.</b> A conditional mean sits far below a 95th-percentile threshold, so the "
        "GLM, SARIMA, XGBoost and LSTM point forecasts never flag a surge. The table therefore scores "
        "probabilities of exceeding the threshold.",
        "<b>Surges behave like noise.</b> The 443 surge hours of 2017 formed 418 episodes, about as many "
        "back-to-back surges as chance predicts (25 vs 23.2). Missed surges look like ordinary hours (every "
        "input |standardised mean difference| &lt; 0.3).",
        "<b>A perfect day-level factor would add only +0.003 PR-AUC</b> [−0.002, +0.008] for hourly surges, so "
        "more day-level covariates are unlikely to help. Real-time operational data (ambulance arrivals, triage "
        "queue, census) is untested.",
    ]
    out += [Paragraph(x, BULLET, bulletText="•") for x in points]
    out.append(P("Sources (a private research repository): results/audit/model_metrics_surge.csv; "
                 "docs/FEATURE_ANALYSIS.md; docs/audits/CONSOLIDATED_AUDIT.md; episode counts in docs/DECISIONS.md "
                 "(D16); point-forecast F1 = 0 in docs/REVIEW.md (R1).", SMALL))
    return out


def inline(s: str) -> str:
    """Markdown inline -> reportlab markup."""
    codes: list[str] = []

    def keep(m):
        codes.append(f"<font name='Mono' size='-1'>{escape(m[1], quote=False)}</font>")
        return f"\x00{len(codes) - 1}\x00"

    s = re.sub(r"`([^`]+)`", keep, s)
    s = escape(s, quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*([^*\s][^*]*?)\*(?![\w*])", r"<i>\1</i>", s)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m[1])], s)


def markdown(text: str) -> list:
    """The subset of Markdown FINAL_REPORT.md uses."""
    out: list = []
    lines = text.splitlines()
    i = 0
    special = re.compile(r"^(#|\||>|```|\s*- |\d+\. )")
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("```"):
            j = next(j for j in range(i + 1, len(lines)) if lines[j].startswith("```"))
            out.append(Preformatted("\n".join(lines[i + 1:j]), CODE))
            i = j + 1
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            out.append(P(inline(line.lstrip("# ")), H2 if level <= 2 else H3))
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.fullmatch(r"[|\s:-]+", lines[i]):
                    rows.append([inline(c.strip()) for c in lines[i].strip().strip("|").split("|")])
                i += 1
            numeric = len(rows[0]) > 5
            out.append(table(rows, PW, 6.6 if len(rows[0]) > 7 else 7.3, left=1 if numeric else len(rows[0])))
        else:
            m = re.match(r"^(> |\s*- |(\d+)\. )", line)
            buf = [line[m.end():] if m else line]
            i += 1
            while i < len(lines) and lines[i].strip():
                nxt = lines[i]
                if line.startswith(">") and nxt.startswith(">"):
                    buf.append(nxt.lstrip("> "))
                elif not special.match(nxt):
                    buf.append(nxt.strip())
                else:
                    break
                i += 1
            body = inline(" ".join(buf))
            if not m:
                out.append(P(body))
            elif m[1] == "> ":
                out.append(P(body, QUOTE))
            else:
                st = SUBBULLET if line.startswith(" ") else BULLET
                out.append(Paragraph(body, st, bulletText=f"{m[2]}." if m[2] else "•"))
    return out


def final_report() -> list:
    text = (ROOT / "FINAL_REPORT.md").read_text()
    text = re.sub(r"\A# .*\n", "", text)
    return turn("P") + [P("5. Full final report (FINAL_REPORT.md)", H1)] + markdown(text)


def figures() -> list:
    f = REPORTS / "figures"
    out = turn("L") + [P("6. Key figures", H1)]
    for i, (title, rel) in enumerate((
            ("MAE by target, 2016 validation", "regression/mae_by_target_val.png"),
            ("Prediction-interval coverage, 2016 validation", "regression/coverage_val.png"),
            ("Demand-class confusion matrix, next 24 h total, 2016 (shows the degenerate 24-hour classes)",
             "classification/confusion_val_window24.png"),
            ("XGBoost feature importance by group (model reliance, not causal effect)",
             "feature_importance/xgboost_shap_groups.png"))):
        if i:
            out.append(PageBreak())
        out += [P(title, H2), image(f / rel, LW, 440), P(f"reports/figures/{rel}", SMALL)]
    return out


def main() -> None:
    times = training_times("--time-training" in sys.argv)
    doc = BaseDocTemplate(str(OUT), title="ED Demand Forecasting — performance report", author="ED forecasting project",
                          invariant=True)
    templates = []
    for name, size in (("P", A4), ("L", landscape(A4))):
        frame = Frame(36, 34, size[0] - 72, size[1] - 68, 0, 0, 0, 0)
        templates.append(PageTemplate(id=name, frames=[frame], onPage=page, pagesize=size))
    doc.addPageTemplates(templates)
    doc.build(title_page(times) + executive_summary() + regression(times) + classification() + surge()
              + final_report() + figures())
    print(f"wrote {OUT} ({doc.page} pages)")


if __name__ == "__main__":
    main()
