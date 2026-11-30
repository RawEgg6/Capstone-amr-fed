"""Render the tables in no_finetune_no_shuffled/tables.md as PNG images. READ-ONLY on results/.

Run: python3 figures/make_tables.py && python3 figures/make_table_images.py
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt

DIR = Path(__file__).resolve().parent / "no_finetune_no_shuffled"
INK, HEAD, ROW_A, ROW_B, EDGE = "#0b0b0b", "#e6dfd4", "#ffffff", "#f6f3ee", "#d9d4cb"
NAMES = ["table_louvain", "table_org10", "table_low_data", "table_new_hospital_median", "table_new_hospital_smallest"]


def parse(md):
    out = []
    for block in md.split("### ")[1:]:
        lines = [l for l in block.strip().splitlines() if l.strip()]
        title = lines[0]
        cells = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines[1:] if not set(l) <= set("|-")]
        out.append((title, cells[0], cells[1:]))
    return out


def num(s):
    m = re.match(r"\s*([-+]?\d*\.\d+)", s)
    return float(m.group(1)) if m else None


def render(name, title, header, body, bold_best):
    n_cols = len(header)
    widths = [max(len(header[j]), *(len(r[j]) for r in body)) + 4 for j in range(n_cols)]
    total = sum(widths)
    fig_w = total * 0.115
    row_h = 0.42
    fig, ax = plt.subplots(figsize=(fig_w, row_h * (len(body) + 3)))
    ax.set_xlim(0, total)
    ax.set_ylim(len(body) + 2.15, 0)
    ax.axis("off")
    ax.text(0, 0.35, title, fontsize=11, fontweight="bold", color=INK, va="center")
    best = {}
    if bold_best:
        for j in range(1, n_cols):
            vals = [num(r[j]) for r in body]
            if all(v is not None for v in vals):
                best[j] = max(vals)
    y0 = 1.0
    for i, r in enumerate([header] + body):
        y = y0 + i
        ax.add_patch(plt.Rectangle((0, y), total, 1, fc=HEAD if i == 0 else (ROW_A if i % 2 else ROW_B), ec=EDGE, lw=0.6))
        x = 0
        for j, c in enumerate(r):
            is_best = i > 0 and j in best and num(c) == best[j]
            ax.text(x + 1.2, y + 0.5, c, fontsize=10, va="center", color=INK,
                    fontweight="bold" if i == 0 or is_best else "normal")
            x += widths[j]
    fig.savefig(DIR / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


tables = parse((DIR / "tables.md").read_text())
for name, (title, header, body) in zip(NAMES, tables):
    render(name, title, header, body, bold_best=name in ("table_louvain", "table_org10"))
