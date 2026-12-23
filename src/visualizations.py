"""Generate 10 Publication-Quality Maritime-Themed Charts (PNG) for Titanic Study.

Uses Pillow (PIL) with 2x supersampled anti-aliasing and crisp Windows typography.
All charts are saved to `charts/` in a deep North Atlantic navy + ice-cyan + gold theme.
"""

from __future__ import annotations

import json
import math
import os
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "titanic_cleaned.csv")
SUMMARY_PATH = os.path.join(BASE_DIR, "data", "processed", "analysis_summary.json")
MODEL_RESULTS_PATH = os.path.join(BASE_DIR, "models", "model_results.json")
CHARTS_DIR = os.path.join(BASE_DIR, "charts")

# Maritime Dark Palette (distinct from Netflix red!)
BG = "#0B1220"
CARD = "#131C2E"
GRID = "#24324D"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
CYAN = "#38BDF8"
GREEN = "#22C55E"
ROSE = "#F43F5E"
GOLD = "#F59E0B"
PURPLE = "#A855F7"
TEAL = "#14B8A6"

SCALE = 2


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size * SCALE)
    return ImageFont.load_default()


def new_canvas(w: int = 1280, h: int = 760):
    img = Image.new("RGB", (w * SCALE, h * SCALE), BG)
    return img, ImageDraw.Draw(img)


def save_canvas(img: Image.Image, filename: str, w: int = 1280, h: int = 760) -> str:
    os.makedirs(CHARTS_DIR, exist_ok=True)
    out = img.resize((w, h), resample=Image.Resampling.LANCZOS)
    path = os.path.join(CHARTS_DIR, filename)
    out.save(path, format="PNG", optimize=True)
    return path


def draw_header(draw: ImageDraw.ImageDraw, title: str, subtitle: str, w: int = 1280) -> None:
    s = SCALE
    draw.rectangle([0, 0, w * s, 6 * s], fill=CYAN)
    draw.rounded_rectangle([48 * s, 28 * s, 168 * s, 54 * s], radius=4 * s, fill="#0EA5E9")
    draw.text((108 * s, 41 * s), "TITANIC EDA", font=load_font(12, bold=True), fill="#FFFFFF", anchor="mm")
    draw.text((48 * s, 72 * s), title, font=load_font(28, bold=True), fill=TEXT)
    draw.text((48 * s, 110 * s), subtitle, font=load_font(14), fill=MUTED)
    draw.line([(48 * s, 138 * s), ((w - 48) * s, 138 * s)], fill=GRID, width=1 * s)


def draw_footer(draw: ImageDraw.ImageDraw, note: str, w: int = 1280, h: int = 760) -> None:
    s = SCALE
    draw.text((48 * s, (h - 26) * s), note, font=load_font(11), fill="#64748B", anchor="lm")
    draw.text(((w - 48) * s, (h - 26) * s), "Source: Titanic Passenger Sample Manifest (n=1,200)", font=load_font(11), fill="#64748B", anchor="rm")


def interp_color(val: float, c_low: tuple[int, int, int], c_high: tuple[int, int, int]) -> str:
    val = max(0.0, min(1.0, val))
    return f"#{int(c_low[0]+(c_high[0]-c_low[0])*val):02x}{int(c_low[1]+(c_high[1]-c_low[1])*val):02x}{int(c_low[2]+(c_high[2]-c_low[2])*val):02x}"


def chart_01_overall_survival(summary: dict) -> str:
    w, h = 1280, 720
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Overall Passenger Survival Breakdown", "Share and count of Titanic passengers who survived vs. did not survive", w)

    surv = summary["survived_count"]
    died = summary["died_count"]
    total = summary["total_passengers"]
    rate = summary["survival_rate_pct"]

    cx, cy, r_out, r_in = 370 * s, 415 * s, 185 * s, 112 * s
    bbox = [cx - r_out, cy - r_out, cx + r_out, cy + r_out]
    s_ang = 360 * (surv / total)
    draw.pieslice(bbox, start=-90, end=-90 + s_ang, fill=GREEN)
    draw.pieslice(bbox, start=-90 + s_ang, end=270, fill=ROSE)
    draw.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], fill=BG)
    draw.text((cx, cy - 14 * s), f"{rate}%", font=load_font(42, bold=True), fill=GREEN, anchor="mm")
    draw.text((cx, cy + 28 * s), "SURVIVED", font=load_font(13, bold=True), fill=MUTED, anchor="mm")

    cards = [
        ("SURVIVED", f"{surv:,}", f"{rate}% of passengers", GREEN, 670, 230),
        ("DID NOT SURVIVE", f"{died:,}", f"{100 - rate:.1f}% of passengers", ROSE, 670, 390),
    ]
    for lbl, val, sub, col, x, y in cards:
        draw.rounded_rectangle([x * s, y * s, 1190 * s, (y + 125) * s], radius=12 * s, fill=CARD, outline=GRID, width=1 * s)
        draw.rounded_rectangle([x * s, y * s, (x + 10) * s, (y + 125) * s], radius=4 * s, fill=col)
        draw.text(((x + 34) * s, (y + 26) * s), lbl, font=load_font(14, bold=True), fill=col)
        draw.text(((x + 34) * s, (y + 52) * s), val, font=load_font(38, bold=True), fill=TEXT)
        draw.text(((x + 280) * s, (y + 68) * s), sub, font=load_font(18), fill=MUTED, anchor="lm")

    bx0, by0, bx1, by1 = 670 * s, 565 * s, 1190 * s, 600 * s
    sx = bx0 + int((bx1 - bx0) * (surv / total))
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=8 * s, fill=ROSE)
    draw.rounded_rectangle([bx0, by0, sx, by1], radius=8 * s, fill=GREEN)
    draw.text((bx0, by0 - 20 * s), f"Total Manifest: {total:,} passengers (avg age {summary['age_stats']['mean']} yrs, avg fare £{summary['fare_stats']['mean']})", font=load_font(13, bold=True), fill=MUTED)

    draw_footer(draw, "01 • Overall Survival Outcome", w, h)
    return save_canvas(img, "01_overall_survival.png", w, h)


def draw_survival_rate_bars(
    filename: str,
    title: str,
    subtitle: str,
    rows: list[dict],
    accent_color: str = CYAN,
    footer: str = "",
) -> str:
    w, h = 1280, 740
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, title, subtitle, w)

    left, top, right, bottom = 110 * s, 210 * s, 1185 * s, 620 * s
    pw, ph = right - left, bottom - top
    n = len(rows)
    slot_w = pw / n
    bar_w = min(slot_w * 0.56, 150 * s)

    for pct in [0, 20, 40, 60, 80, 100]:
        yy = bottom - int(ph * pct / 100)
        draw.line([(left, yy), (right, yy)], fill=GRID, width=1 * s)
        draw.text((left - 14 * s, yy), f"{pct}%", font=load_font(12), fill=MUTED, anchor="rm")

    for i, r in enumerate(rows):
        cx = int(left + slot_w * (i + 0.5))
        x0, x1 = int(cx - bar_w / 2), int(cx + bar_w / 2)
        bh = int(ph * (r["rate_pct"] / 100.0))
        col = GREEN if r["rate_pct"] >= 60 else (accent_color if r["rate_pct"] >= 35 else ROSE)
        draw.rounded_rectangle([x0, bottom - bh, x1, bottom], radius=8 * s, fill=col)
        draw.text((cx, bottom - bh - 16 * s), f"{r['rate_pct']:.1f}%", font=load_font(17, bold=True), fill=TEXT, anchor="mb")
        draw.text((cx, bottom + 20 * s), r["label"].title(), font=load_font(14, bold=True), fill=TEXT, anchor="mt")
        draw.text((cx, bottom + 46 * s), f"{r['survived']}/{r['total']} survived", font=load_font(12), fill=MUTED, anchor="mt")

    draw_footer(draw, footer, w, h)
    return save_canvas(img, filename, w, h)


def chart_02_by_sex(summary: dict) -> str:
    return draw_survival_rate_bars(
        "02_survival_by_sex.png",
        "Survival Rate by Gender",
        "Women survived at nearly 4× the rate of men under 'women and children first'",
        summary["by_sex"], CYAN, "02 • Gender Survival Disparity",
    )


def chart_03_by_class(summary: dict) -> str:
    return draw_survival_rate_bars(
        "03_survival_by_class.png",
        "Survival Rate by Passenger Class",
        "Sharp survival gradient from 1st Class luxury cabins to 3rd Class steerage",
        summary["by_class"], GOLD, "03 • Socioeconomic Class Impact",
    )


def chart_04_by_age_group(summary: dict) -> str:
    return draw_survival_rate_bars(
        "04_survival_by_age_group.png",
        "Survival Rate by Age Group",
        "Children (0–11) benefited from evacuation priority compared to adults and seniors",
        summary["by_age_group"], CYAN, "04 • Age Group Analysis",
    )


def chart_05_age_distribution(df: pd.DataFrame) -> str:
    w, h = 1280, 760
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Age Distribution: Survived vs. Did Not Survive", "Overlaid passenger age histogram (5-year bins) showing youth survival spike", w)

    bins = np.arange(0, 85, 5)
    c_surv, _ = np.histogram(df.loc[df["Survived"] == 1, "Age"].values, bins=bins)
    c_died, _ = np.histogram(df.loc[df["Survived"] == 0, "Age"].values, bins=bins)
    max_c = int(max(c_surv.max(), c_died.max()) * 1.18)

    left, top, right, bottom = 95 * s, 210 * s, 1210 * s, 645 * s
    pw, ph = right - left, bottom - top

    for i in range(6):
        val = int(max_c * i / 5)
        yy = bottom - int(ph * val / max_c)
        draw.line([(left, yy), (right, yy)], fill=GRID, width=1 * s)
        draw.text((left - 12 * s, yy), str(val), font=load_font(11), fill=MUTED, anchor="rm")

    slot_w = pw / len(c_surv)
    half_w = slot_w * 0.40
    for i in range(len(c_surv)):
        cx = left + (i + 0.5) * slot_w
        bh_d = int(ph * c_died[i] / max_c)
        bh_s = int(ph * c_surv[i] / max_c)
        draw.rounded_rectangle([int(cx - half_w - 1), bottom - bh_d, int(cx - 1), bottom], radius=3 * s, fill=ROSE)
        draw.rounded_rectangle([int(cx + 1), bottom - bh_s, int(cx + half_w + 1), bottom], radius=3 * s, fill=GREEN)

    for b in range(0, 81, 10):
        xx = left + int(pw * b / 80)
        draw.text((xx, bottom + 16 * s), f"{b}y", font=load_font(12), fill=MUTED, anchor="mt")

    # Legend
    lx = 100 * s
    for lbl, col in [("Did Not Survive", ROSE), ("Survived", GREEN)]:
        draw.rounded_rectangle([lx, 166 * s, lx + 20 * s, 186 * s], radius=4 * s, fill=col)
        draw.text((lx + 28 * s, 176 * s), lbl, font=load_font(13, bold=True), fill=TEXT, anchor="lm")
        lx += 195 * s

    draw_footer(draw, "05 • Age Distribution Comparison", w, h)
    return save_canvas(img, "05_age_distribution_by_survival.png", w, h)


def chart_06_fare_by_class(df: pd.DataFrame, summary: dict) -> str:
    w, h = 1280, 740
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Survival Rate by Ticket Fare Band & Class", "Higher ticket fares strongly correlate with cabin access and survival probability", w)

    # Left: Fare band bars
    rows = summary["by_fare_band"]
    left, top, right, bottom = 95 * s, 210 * s, 770 * s, 615 * s
    pw, ph = right - left, bottom - top
    for pct in [0, 25, 50, 75, 100]:
        yy = bottom - int(ph * pct / 100)
        draw.line([(left, yy), (right, yy)], fill=GRID, width=1 * s)
        draw.text((left - 12 * s, yy), f"{pct}%", font=load_font(11), fill=MUTED, anchor="rm")
    slot_w = pw / len(rows)
    for i, r in enumerate(rows):
        cx = int(left + (i + 0.5) * slot_w)
        bw = int(slot_w * 0.58)
        bh = int(ph * r["rate_pct"] / 100)
        col = [ROSE, GOLD, CYAN, GREEN][i]
        draw.rounded_rectangle([cx - bw // 2, bottom - bh, cx + bw // 2, bottom], radius=6 * s, fill=col)
        draw.text((cx, bottom - bh - 12 * s), f"{r['rate_pct']}%", font=load_font(14, bold=True), fill=TEXT, anchor="mb")
        draw.text((cx, bottom + 16 * s), r["label"], font=load_font(11, bold=True), fill=TEXT, anchor="mt")
        draw.text((cx, bottom + 36 * s), f"n={r['total']}", font=load_font(11), fill=MUTED, anchor="mt")

    # Right: Average fare card by class & survival
    draw.rounded_rectangle([815 * s, 210 * s, 1225 * s, 615 * s], radius=12 * s, fill=CARD, outline=GRID, width=1 * s)
    draw.text((845 * s, 236 * s), "Average Fare (£) by Class", font=load_font(17, bold=True), fill=TEXT)
    y = 292
    for cl, col in [("1st Class", GOLD), ("2nd Class", CYAN), ("3rd Class", "#64748B")]:
        sub = df[df["ClassLabel"] == cl]
        mean_all = float(sub["Fare"].mean())
        mean_s = float(sub.loc[sub["Survived"] == 1, "Fare"].mean())
        mean_d = float(sub.loc[sub["Survived"] == 0, "Fare"].mean())
        draw.text((845 * s, y * s), cl, font=load_font(15, bold=True), fill=col)
        draw.text((1195 * s, y * s), f"Avg £{mean_all:.2f}", font=load_font(13, bold=True), fill=TEXT, anchor="ra")
        draw.text((845 * s, (y + 28) * s), f"Survived: £{mean_s:.2f}   •   Died: £{mean_d:.2f}", font=load_font(12), fill=MUTED)
        y += 92
    draw.line([(845 * s, 558 * s), (1195 * s, 558 * s)], fill=GRID, width=1 * s)
    draw.text((845 * s, 574 * s), f"Cabin Recorded Survival: {summary['by_cabin'][0]['rate_pct']}% vs. {summary['by_cabin'][1]['rate_pct']}%", font=load_font(12, bold=True), fill=GREEN)

    draw_footer(draw, "06 • Ticket Fare & Cabin Effect", w, h)
    return save_canvas(img, "06_fare_and_survival.png", w, h)


def chart_07_sex_class_heatmap(summary: dict) -> str:
    w, h = 1280, 720
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Survival Rate Heatmap: Gender × Passenger Class", "Combining sex and ticket class reveals the sharpest survival contrast on board", w)

    hm = summary["sex_class_heatmap"]
    sexes = hm["sexes"]
    classes = hm["classes"]
    rates = hm["rates"]
    counts = hm["counts"]

    left, top, right, bottom = 210 * s, 230 * s, 1170 * s, 595 * s
    cw = (right - left) / len(classes)
    ch = (bottom - top) / len(sexes)

    for j, cl in enumerate(classes):
        draw.text((int(left + (j + 0.5) * cw), top - 20 * s), cl, font=load_font(17, bold=True), fill=TEXT, anchor="mb")

    for i, sx in enumerate(sexes):
        draw.text((left - 24 * s, int(top + (i + 0.5) * ch)), sx, font=load_font(18, bold=True), fill=TEXT, anchor="rm")
        for j in range(len(classes)):
            val = rates[i][j]
            cnt = counts[i][j]
            frac = val / 100.0
            col = interp_color(frac, (127, 29, 29), (22, 163, 74)) if frac >= 0.45 else interp_color(frac / 0.45, (159, 18, 57), (217, 119, 6))
            x0, y0 = int(left + j * cw + 8 * s), int(top + i * ch + 8 * s)
            x1, y1 = int(left + (j + 1) * cw - 8 * s), int(top + (i + 1) * ch - 8 * s)
            draw.rounded_rectangle([x0, y0, x1, y1], radius=14 * s, fill=col)
            draw.text(((x0 + x1) // 2, (y0 + y1) // 2 - 14 * s), f"{val:.1f}%", font=load_font(34, bold=True), fill="#FFFFFF", anchor="mm")
            draw.text(((x0 + x1) // 2, (y0 + y1) // 2 + 28 * s), f"n = {cnt} passengers", font=load_font(13, bold=True), fill="#E2E8F0", anchor="mm")

    draw_footer(draw, "07 • Gender × Class Interaction", w, h)
    return save_canvas(img, "07_sex_class_heatmap.png", w, h)


def chart_08_family_and_port(summary: dict) -> str:
    w, h = 1280, 740
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Survival by Family Size & Embarkation Port", "Small families (2–4) and Cherbourg passengers recorded noticeably higher survival", w)

    # Left panel: Family Size
    panels = [
        (55, 620, "By Family Category", summary["by_family"], CYAN),
        (660, 1225, "By Embarkation Port", summary["by_embarked"], GOLD),
    ]
    for x0_p, x1_p, ptitle, rows, col_mid in panels:
        draw.rounded_rectangle([x0_p * s, 185 * s, x1_p * s, 650 * s], radius=12 * s, fill=CARD, outline=GRID, width=1 * s)
        draw.text(((x0_p + 28) * s, 210 * s), ptitle, font=load_font(17, bold=True), fill=TEXT)
        left, right, top, bottom = (x0_p + 55) * s, (x1_p - 35) * s, 270 * s, 560 * s
        pw, ph = right - left, bottom - top
        for pct in [0, 25, 50, 75]:
            yy = bottom - int(ph * pct / 80)
            draw.line([(left, yy), (right, yy)], fill=GRID, width=1 * s)
            draw.text((left - 8 * s, yy), f"{pct}%", font=load_font(10), fill=MUTED, anchor="rm")
        slot_w = pw / len(rows)
        for i, r in enumerate(rows):
            cx = int(left + (i + 0.5) * slot_w)
            bw = int(slot_w * 0.52)
            bh = int(ph * min(r["rate_pct"], 80) / 80)
            col = GREEN if r["rate_pct"] >= 45 else (col_mid if r["rate_pct"] >= 33 else ROSE)
            draw.rounded_rectangle([cx - bw // 2, bottom - bh, cx + bw // 2, bottom], radius=7 * s, fill=col)
            draw.text((cx, bottom - bh - 12 * s), f"{r['rate_pct']}%", font=load_font(15, bold=True), fill=TEXT, anchor="mb")
            draw.text((cx, bottom + 16 * s), r["label"], font=load_font(13, bold=True), fill=TEXT, anchor="mt")
            draw.text((cx, bottom + 38 * s), f"{r['survived']}/{r['total']}", font=load_font(11), fill=MUTED, anchor="mt")

    draw_footer(draw, "08 • Family Structure & Boarding Port", w, h)
    return save_canvas(img, "08_family_and_port_survival.png", w, h)


def chart_09_model_roc_and_metrics(results: dict) -> str:
    w, h = 1360, 780
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Survival Prediction Models — ROC Curves & Evaluation", "80/20 Train/Test split • 4 classifiers evaluated on Accuracy, F1 & ROC-AUC", w)

    # Panel 1: ROC Curves
    draw.rounded_rectangle([55 * s, 165 * s, 535 * s, 695 * s], radius=12 * s, fill=CARD, outline=GRID, width=1 * s)
    draw.text((80 * s, 184 * s), "ROC Curves Comparison", font=load_font(16, bold=True), fill=TEXT)
    rx0, ry0, rx1, ry1 = 105 * s, 232 * s, 495 * s, 610 * s
    for t in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xx = rx0 + int((rx1 - rx0) * t)
        yy = ry1 - int((ry1 - ry0) * t)
        draw.line([(xx, ry0), (xx, ry1)], fill=GRID, width=1 * s)
        draw.line([(rx0, yy), (rx1, yy)], fill=GRID, width=1 * s)
        draw.text((xx, ry1 + 10 * s), f"{t:.2f}", font=load_font(10), fill=MUTED, anchor="mt")
        draw.text((rx0 - 8 * s, yy), f"{t:.2f}", font=load_font(10), fill=MUTED, anchor="rm")
    # Random diagonal
    for k in range(0, 20):
        x_a = rx0 + int((rx1 - rx0) * k / 20)
        y_a = ry1 - int((ry1 - ry0) * k / 20)
        x_b = rx0 + int((rx1 - rx0) * (k + 0.5) / 20)
        y_b = ry1 - int((ry1 - ry0) * (k + 0.5) / 20)
        draw.line([(x_a, y_a), (x_b, y_b)], fill="#64748B", width=2 * s)

    colors = [CYAN, GREEN, GOLD, PURPLE]
    ly = 636
    for idx, m in enumerate(results["models"]):
        pts = [(rx0 + int((rx1 - rx0) * p["fpr"]), ry1 - int((ry1 - ry0) * p["tpr"])) for p in m["roc_curve"]]
        draw.line(pts, fill=colors[idx], width=3 * s, joint="curve")
        col_x = 80 if idx % 2 == 0 else 305
        row_y = ly if idx < 2 else ly + 26
        draw.line([(col_x * s, row_y * s), ((col_x + 20) * s, row_y * s)], fill=colors[idx], width=4 * s)
        short = m["model"].replace("Boosted Stumps (GBDT)", "GBDT").replace("Gaussian Naive Bayes", "Naive Bayes").replace("Logistic Regression", "Logistic")
        draw.text(((col_x + 28) * s, row_y * s), f"{short} ({m['roc_auc']:.3f})", font=load_font(11, bold=True), fill=TEXT, anchor="lm")

    # Panel 2: Metrics Bars
    draw.rounded_rectangle([560 * s, 165 * s, 965 * s, 695 * s], radius=12 * s, fill=CARD, outline=GRID, width=1 * s)
    draw.text((585 * s, 184 * s), "Classifier Metrics Leaderboard", font=load_font(16, bold=True), fill=TEXT)
    y0 = 232
    for m in results["models"]:
        draw.text((585 * s, y0 * s), m["model"], font=load_font(13, bold=True), fill=TEXT)
        for lbl, key, col, off in [("Acc", "accuracy", CYAN, 22), ("F1", "f1", GREEN, 46), ("AUC", "roc_auc", GOLD, 70)]:
            val = m[key]
            draw.text((585 * s, (y0 + off + 7) * s), lbl, font=load_font(11), fill=MUTED, anchor="lm")
            bx0, bx1 = 635 * s, 900 * s
            draw.rounded_rectangle([bx0, (y0 + off) * s, bx1, (y0 + off + 14) * s], radius=4 * s, fill="#1E293B")
            draw.rounded_rectangle([bx0, (y0 + off) * s, bx0 + int((bx1 - bx0) * val), (y0 + off + 14) * s], radius=4 * s, fill=col)
            draw.text((908 * s, (y0 + off + 7) * s), f"{val:.3f}", font=load_font(11, bold=True), fill=TEXT, anchor="lm")
        y0 += 112

    # Panel 3: Confusion Matrix (Best AUC model) + Top Features
    best = max(results["models"], key=lambda m: m["roc_auc"])
    cm = best["confusion_matrix"]
    draw.rounded_rectangle([990 * s, 165 * s, 1310 * s, 425 * s], radius=12 * s, fill=CARD, outline=GRID, width=1 * s)
    draw.text((1015 * s, 184 * s), "Confusion Matrix (Best)", font=load_font(15, bold=True), fill=TEXT)
    draw.text((1015 * s, 206 * s), best["model"], font=load_font(11), fill=CYAN)
    cw, ch = 112 * s, 74 * s
    ox, oy = 1068 * s, 248 * s
    for cx_i, cy_i, tag, val, bg in [(0, 0, "TN", cm["tn"], "#0F4C81"), (1, 0, "FP", cm["fp"], "#7F1D1D"), (0, 1, "FN", cm["fn"], "#7F1D1D"), (1, 1, "TP", cm["tp"], "#14532D")]:
        x0 = ox + cx_i * (cw + 8 * s)
        y0_c = oy + cy_i * (ch + 8 * s)
        draw.rounded_rectangle([x0, y0_c, x0 + cw, y0_c + ch], radius=8 * s, fill=bg)
        draw.text((x0 + cw // 2, y0_c + 26 * s), str(val), font=load_font(22, bold=True), fill=TEXT, anchor="mm")
        draw.text((x0 + cw // 2, y0_c + 52 * s), tag, font=load_font(11, bold=True), fill="#CBD5E1", anchor="mm")

    # Top Features
    draw.rounded_rectangle([990 * s, 445 * s, 1310 * s, 695 * s], radius=12 * s, fill=CARD, outline=GRID, width=1 * s)
    draw.text((1015 * s, 464 * s), "Top Survival Drivers", font=load_font(15, bold=True), fill=TEXT)
    fy = 500
    for f in results["top_features"][:7]:
        col = GREEN if f["weight"] > 0 else ROSE
        draw.text((1015 * s, fy * s), f["feature"], font=load_font(12, bold=True), fill=TEXT)
        draw.text((1288 * s, fy * s), f"{f['weight']:+.2f}", font=load_font(12, bold=True), fill=col, anchor="ra")
        fy += 26

    draw_footer(draw, "09 • Machine Learning Evaluation (80/20 Split)", w, h)
    return save_canvas(img, "09_model_roc_and_metrics.png", w, h)


def chart_10_correlation_heatmap(summary: dict) -> str:
    w, h = 1280, 780
    s = SCALE
    img, draw = new_canvas(w, h)
    draw_header(draw, "Feature Correlation Matrix", "Pearson correlations with Survival across passenger demographics & ticket features", w)

    cm = summary["corr_matrix"]
    cols = cm["columns"]
    mat = np.array(cm["values"], dtype=float)
    n = len(cols)

    left, top, right, bottom = 195 * s, 210 * s, 1095 * s, 680 * s
    cw, ch = (right - left) / n, (bottom - top) / n

    for i in range(n):
        draw.text((left - 14 * s, int(top + (i + 0.5) * ch)), cols[i], font=load_font(12, bold=True), fill=TEXT, anchor="rm")
        draw.text((int(left + (i + 0.5) * cw), top - 16 * s), cols[i], font=load_font(11, bold=True), fill=MUTED, anchor="mb")
        for j in range(n):
            v = mat[i, j]
            col = interp_color(v, (30, 41, 59), (14, 165, 233)) if v >= 0 else interp_color(-v, (30, 41, 59), (244, 63, 94))
            x0, y0 = int(left + j * cw + 3 * s), int(top + i * ch + 3 * s)
            x1, y1 = int(left + (j + 1) * cw - 3 * s), int(top + (i + 1) * ch - 3 * s)
            draw.rounded_rectangle([x0, y0, x1, y1], radius=5 * s, fill=col)
            draw.text(((x0 + x1) // 2, (y0 + y1) // 2), f"{v:+.2f}", font=load_font(12, bold=True), fill="#FFFFFF" if abs(v) > 0.3 else TEXT, anchor="mm")

    lx, ly0, ly1 = 1130 * s, 245 * s, 645 * s
    for k in range(60):
        frac = 1.0 - (k / 59.0) * 2.0
        col = interp_color(frac, (30, 41, 59), (14, 165, 233)) if frac >= 0 else interp_color(-frac, (30, 41, 59), (244, 63, 94))
        yy0 = int(ly0 + (ly1 - ly0) * k / 60)
        yy1 = int(ly0 + (ly1 - ly0) * (k + 1) / 60) + 1
        draw.rectangle([lx, yy0, lx + 24 * s, yy1], fill=col)
    draw.text((lx + 34 * s, ly0), "+1.0", font=load_font(11, bold=True), fill=TEXT, anchor="lm")
    draw.text((lx + 34 * s, (ly0 + ly1) // 2), "0.0", font=load_font(11), fill=MUTED, anchor="lm")
    draw.text((lx + 34 * s, ly1), "-1.0", font=load_font(11, bold=True), fill=TEXT, anchor="lm")

    draw_footer(draw, "10 • Correlation Analysis", w, h)
    return save_canvas(img, "10_correlation_heatmap.png", w, h)


def generate_all_charts() -> list[str]:
    df = pd.read_csv(CLEAN_PATH)
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(MODEL_RESULTS_PATH, "r", encoding="utf-8") as f:
        results = json.load(f)

    return [
        chart_01_overall_survival(summary),
        chart_02_by_sex(summary),
        chart_03_by_class(summary),
        chart_04_by_age_group(summary),
        chart_05_age_distribution(df),
        chart_06_fare_by_class(df, summary),
        chart_07_sex_class_heatmap(summary),
        chart_08_family_and_port(summary),
        chart_09_model_roc_and_metrics(results),
        chart_10_correlation_heatmap(summary),
    ]


def main() -> None:
    paths = generate_all_charts()
    print(f"Generated {len(paths)} PNG charts in {CHARTS_DIR}:")
    for p in paths:
        print(f"  - {os.path.basename(p)} ({os.path.getsize(p) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
