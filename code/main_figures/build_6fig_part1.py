import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon, Circle
from matplotlib.lines import Line2D
from pathlib import Path
try:
    import pypdfium2 as pdfium
except ImportError:
    pdfium = None

BASE = Path(__file__).resolve().parent
SRC = BASE / 'data/source'
FIG2D_DIR = BASE / 'data/fig2d'
OUT_DIR = BASE / 'output'
PREV_DIR = BASE / 'preview'
OUT_DIR.mkdir(parents=True, exist_ok=True)
PREV_DIR.mkdir(parents=True, exist_ok=True)

# Pure NMI typography & vector config (no crosshair lines, no page banners)
mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica'],
    'mathtext.fontset': 'dejavusans',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
    'axes.unicode_minus': True,
    'axes.edgecolor': '#000000',
    'axes.linewidth': 0.65,
    'xtick.color': '#000000',
    'ytick.color': '#000000',
    'xtick.major.width': 0.65,
    'ytick.major.width': 0.65,
    'xtick.major.size': 2.5,
    'ytick.major.size': 2.5,
    'xtick.direction': 'out',
    'ytick.direction': 'out',
    'text.color': '#000000',
})

BLK = '#000000'
SLATE_DK = '#334155'
NEUTRAL = '#64748B'
NEUTRAL_LT = '#94A3B8'
PALE = '#F8FAFC'
GRAY = '#E2E8F0'
REF_GRAY = '#D6DCE2'

BLUE = '#2B6CB0'
BLUE_FILL = '#EBF4FF'
CORAL = '#D95F3B'
CORAL_FILL = '#FFF1EC'
TEAL = '#1F8A70'
TEAL_FILL = '#E8F6F2'
PURPLE = '#6B4C9A'
PURPLE_LT = '#B49FD3'
PURPLE_FILL = '#F3EFFA'
AMBER = '#E6B85C'

MM = 1.0 / 25.4


def shadow_card(ax, x, y, w, h, fc, ec, lw=0.65, rad=1.6, ls='-', shadow=True, zorder=3):
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.5, y - 0.55), w, h,
            boxstyle=f'round,pad=0,rounding_size={rad}',
            facecolor='#000000', edgecolor='none', alpha=0.06, zorder=zorder - 1
        )
        ax.add_patch(sh)
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad=0,rounding_size={rad}',
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(p)
    return p


def ortho_path(ax, pts, col=BLK, lw=0.75, arrow=True, zorder=4):
    for i in range(len(pts) - (2 if arrow else 1)):
        ax.plot([pts[i][0], pts[i + 1][0]], [pts[i][1], pts[i + 1][1]],
                color=col, lw=lw, solid_capstyle='round', solid_joinstyle='round', zorder=zorder)
    if arrow:
        ax.add_patch(FancyArrowPatch(
            pts[-2], pts[-1], arrowstyle='-|>,head_length=3.0,head_width=1.7',
            color=col, lw=lw, shrinkA=0, shrinkB=0, zorder=zorder
        ))


def draw_iso_tensor(ax, x0, y0, base_col=NEUTRAL, seed=1, n_slices=3, w=5.6, h=8.0, dx=1.45, dy=0.85, shear=1.5):
    rng = np.random.default_rng(seed)
    nr, nc = 3, 3
    for s in range(n_slices):
        sx = x0 + s * dx
        sy = y0 + (n_slices - 1 - s) * dy
        p0 = np.array([sx, sy])
        p1 = np.array([sx + w, sy + shear])
        p2 = np.array([sx + w, sy + shear + h])
        p3 = np.array([sx, sy + h])
        ax.add_patch(Polygon([p0, p1, p2, p3], closed=True, fc='white', ec=base_col, lw=0.45, zorder=4 + s * 2))
        for r in range(nr):
            for c in range(nc):
                u0, u1 = c / nc, (c + 1) / nc
                v0, v1 = r / nr, (r + 1) / nr
                def pt(u, v):
                    return (1 - u) * (1 - v) * p0 + u * (1 - v) * p1 + u * v * p2 + (1 - u) * v * p3
                cell = [pt(u0, v0), pt(u1, v0), pt(u1, v1), pt(u0, v1)]
                ax.add_patch(Polygon(cell, closed=True, fc=base_col, ec='white', lw=0.18,
                                     alpha=rng.uniform(0.18, 0.72), zorder=5 + s * 2))
        ax.add_patch(Polygon([p0, p1, p2, p3], closed=True, fc='none', ec=base_col, lw=0.5, zorder=5 + s * 2 + 0.5))


def draw_vector_tokens(ax, x0, y0, col=NEUTRAL, fill=PALE, n=4):
    for i in range(n):
        ty = y0 + i * 2.85
        shadow_card(ax, x0, ty, 2.8, 2.1, fill, col, lw=0.5, rad=0.45, shadow=False, zorder=5)


def panel_title(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=10.0, fontweight='bold', color=BLK, ha='left', va='top')
    fig.text(x + 0.024, y - 0.002, title, fontsize=8.0, fontweight='bold', color=BLK, ha='left', va='top')


def save_both(fig, stem):
    pdf_path = OUT_DIR / f'{stem}.pdf'
    png_path = OUT_DIR / f'{stem}.png'
    prev_path = PREV_DIR / f'{stem}_preview.png'
    fig.savefig(pdf_path, format='pdf')
    fig.savefig(png_path, format='png', dpi=300)
    plt.close(fig)
    pdfium.PdfDocument(str(pdf_path))[0].render(scale=3.0).to_pil().save(str(prev_path))
    print(f'Saved {stem}: PDF + 300DPI PNG')


# ==============================================================================
# FIGURE 1: Experimental design & two contrasting regimes (183 mm x 122 mm)
# ==============================================================================
def build_fig1():
    enc = pd.read_csv(SRC / 'encoders.csv', encoding='utf-8-sig')

    def get_acc(task, model):
        row = enc[(enc.task == task) & (enc.model == model)].iloc[0]
        return float(row.R_fixed), float(row.R_tuned)

    b_sim_f, b_sim_t = get_acc('Banking77', 'simcse_unsup_bert')
    b_lab_f, b_lab_t = get_acc('Banking77', 'labse')
    c_mpn_f, c_mpn_t = get_acc('CLINC150', 'mpnet_base')
    c_gtr_f, c_gtr_t = get_acc('CLINC150', 'gtr_t5_base')

    b_gap_f, b_gap_t = b_sim_f - b_lab_f, b_sim_t - b_lab_t
    c_gap_f, c_gap_t = c_mpn_f - c_gtr_f, c_mpn_t - c_gtr_t
    lead_pct = (c_gap_t - c_gap_f) / c_gap_f * 100.0

    fig = plt.figure(figsize=(183 * MM, 122 * MM), facecolor='white')

    # --- Panel a: Compact, high-density 4-stage pipeline schematic (Ref #2 grounded palette) ---
    panel_title(fig, 0.014, 0.982, 'a', 'Paired evaluation of two frozen encoders under fixed vs tuned linear probes')

    SCH_GRY_BG, SCH_GRY = '#ECEFF2', '#5B6775'
    SCH_BLU_BG, SCH_BLU_IN, SCH_BLU = '#DCEAF7', '#EFF6FC', '#2B5B84'
    SCH_ORG_BG, SCH_ORG_IN, SCH_ORG = '#FBE5D6', '#FFF3EB', '#C45A2C'
    SCH_GRN_BG, SCH_GRN_IN, SCH_GRN = '#DFECD5', '#EFF6E9', '#4A753F'
    SCH_GLD_BG, SCH_GLD = '#FDF1CE', '#8F6817'

    ax_a = fig.add_axes([0.014, 0.515, 0.972, 0.425])
    ax_a.set_xlim(0, 180)
    ax_a.set_ylim(0, 68)
    ax_a.axis('off')

    # Stage 1: Shared resampling draw
    shadow_card(ax_a, 1.5, 11.0, 21.5, 49.0, SCH_GRY_BG, SCH_GRY, lw=0.95, rad=2.0, ls='--', shadow=False, zorder=1)
    ax_a.text(12.25, 56.6, 'Shared Split', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')
    for k in [2, 1, 0]:
        ox, oy = 3.8 + k * 1.2, 26.5 + k * 1.1
        shadow_card(ax_a, ox, oy, 14.5, 17.0, 'white', SCH_GRY, lw=0.75, rad=1.2, shadow=(k == 0), zorder=3 + (2 - k) * 2)
    for r in range(4):
        ry = 39.2 - r * 3.1
        ax_a.add_patch(Rectangle((5.4, ry), 1.6, 1.4, fc=BLK, ec='none', zorder=9))
        ax_a.plot([8.0, 16.4 - (r % 2) * 2.1], [ry + 0.7, ry + 0.7], color='#94A3B8', lw=0.85, zorder=9)
    shadow_card(ax_a, 3.8, 13.8, 16.9, 8.2, 'white', SCH_GRY, lw=0.75, rad=1.0, shadow=False, zorder=4)
    ax_a.text(12.25, 17.9, '24 training draws', fontsize=6.0, color=BLK, ha='center', va='center', linespacing=1.12, zorder=5)

    ortho_path(ax_a, [(23.0, 35.5), (26.5, 35.5), (26.5, 47.0), (29.8, 47.0)], col=BLK, lw=0.95)
    ortho_path(ax_a, [(26.5, 35.5), (26.5, 22.0), (29.8, 22.0)], col=BLK, lw=0.95)

    # Stage 2: Frozen Encoders (neutral warm slate, high visual weight)
    shadow_card(ax_a, 30.2, 6.5, 35.0, 58.0, SCH_GRY_BG, SCH_GRY, lw=0.95, rad=2.0, ls='--', shadow=False, zorder=1)
    ax_a.text(47.7, 61.5, 'Frozen Pretrained Encoders', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')

    shadow_card(ax_a, 32.2, 37.0, 31.0, 20.0, 'white', SCH_GRY, lw=0.80, rad=1.6, shadow=True, zorder=2)
    draw_iso_tensor(ax_a, 34.0, 40.0, base_col=SCH_GRY, seed=11)
    ax_a.text(48.0, 50.8, 'Encoder A', fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center', zorder=12)
    ax_a.text(48.0, 45.2, r'$X_A \in \mathbb{R}^{N\times d}$', fontsize=6.0, color=BLK, ha='left', va='center', zorder=12)
    ax_a.text(48.0, 40.2, 'Weights frozen', fontsize=6.0, color=BLK, ha='left', va='center', zorder=12)

    shadow_card(ax_a, 32.2, 10.0, 31.0, 20.0, 'white', SCH_GRY, lw=0.80, rad=1.6, shadow=True, zorder=2)
    draw_iso_tensor(ax_a, 34.0, 13.0, base_col=SCH_GRY, seed=29)
    ax_a.text(48.0, 23.8, 'Encoder B', fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center', zorder=12)
    ax_a.text(48.0, 18.2, r'$X_B \in \mathbb{R}^{N\times d}$', fontsize=6.0, color=BLK, ha='left', va='center', zorder=12)
    ax_a.text(48.0, 13.2, 'Weights frozen', fontsize=6.0, color=BLK, ha='left', va='center', zorder=12)

    # Feature token bus
    ortho_path(ax_a, [(63.2, 47.0), (67.6, 47.0)], col=SCH_GRY, lw=0.85, arrow=False)
    draw_vector_tokens(ax_a, 67.8, 41.4, SCH_GRY, '#F1F3F5', n=4)
    ortho_path(ax_a, [(63.2, 20.0), (67.6, 20.0)], col=SCH_GRY, lw=0.85, arrow=False)
    draw_vector_tokens(ax_a, 67.8, 14.4, SCH_GRY, '#F1F3F5', n=4)

    ax_a.plot([70.9, 74.0, 74.0, 70.9], [47.0, 47.0, 20.0, 20.0], color=BLK, lw=0.95, zorder=3)
    ax_a.scatter([74.0], [33.5], s=14, color=BLK, zorder=5)
    ortho_path(ax_a, [(74.0, 33.5), (76.0, 33.5), (76.0, 49.5), (79.2, 49.5)], col=SCH_BLU, lw=1.05)
    ortho_path(ax_a, [(74.0, 33.5), (76.0, 33.5), (76.0, 19.5), (79.2, 19.5)], col=SCH_ORG, lw=1.05)

    # Stage 3: Two parallel nested probe protocol modules
    # Top: Fixed probe (Grounded Sky-Steel Blue)
    shadow_card(ax_a, 79.6, 36.8, 61.5, 27.7, SCH_BLU_BG, SCH_BLU, lw=0.95, rad=2.0, ls='--', shadow=False, zorder=1)
    ax_a.text(110.35, 61.7, 'Protocol 1: Fixed L2 Probe (Both A & B, C = 1)', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')

    shadow_card(ax_a, 82.0, 40.5, 25.5, 17.5, 'white', SCH_BLU, lw=0.80, rad=1.6, shadow=True, zorder=3)
    ax_a.text(94.75, 53.8, 'Logistic Probe', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=4)
    ax_a.text(94.75, 48.6, 'Same penalty', fontsize=6.0, color=BLK, ha='center', va='center', zorder=4)
    ax_a.text(94.75, 43.8, 'C = 1 (default)', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=4)

    ortho_path(ax_a, [(107.5, 49.2), (112.5, 49.2)], col=SCH_BLU, lw=0.95)

    shadow_card(ax_a, 113.0, 40.5, 25.5, 17.5, 'white', SCH_BLU, lw=0.80, rad=1.6, shadow=True, zorder=3)
    ax_a.text(125.75, 55.2, 'Fixed boundary', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=4)
    ax_a.scatter([117.0, 119.0, 120.2, 118.0, 121.0], [43.2, 46.0, 43.8, 48.8, 47.8], s=7.5, color=SCH_BLU, edgecolors='none', zorder=5)
    ax_a.scatter([129.5, 132.0, 133.5, 131.0, 134.2], [48.6, 45.4, 48.0, 43.0, 44.2], s=7.5, color=SCH_GRY, marker='s', edgecolors='none', zorder=5)
    ax_a.plot([124.0, 127.6], [42.0, 52.0], color=BLK, lw=0.95, zorder=5)
    ax_a.plot([122.4, 126.0], [42.0, 52.0], color=SCH_BLU, lw=0.55, ls='--', zorder=4)
    ax_a.plot([125.6, 129.2], [42.0, 52.0], color=SCH_BLU, lw=0.55, ls='--', zorder=4)

    # Bottom: Tuned probe (Grounded Warm Apricot / Terracotta)
    shadow_card(ax_a, 79.6, 6.5, 61.5, 27.7, SCH_ORG_BG, SCH_ORG, lw=0.95, rad=2.0, ls='--', shadow=False, zorder=1)
    ax_a.text(110.35, 31.4, 'Protocol 2: Validation-Tuned Probe (Both A & B)', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')

    shadow_card(ax_a, 82.0, 10.2, 25.5, 17.5, 'white', SCH_ORG, lw=0.80, rad=1.6, shadow=True, zorder=3)
    ax_a.text(94.75, 24.8, 'Validation Split', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=4)
    ax_a.add_patch(Rectangle((84.5, 17.6), 14.5, 3.4, fc='#DCE1E6', ec=SCH_GRY, lw=0.45, zorder=5))
    ax_a.add_patch(Rectangle((99.0, 17.6), 6.0, 3.4, fc=SCH_ORG, ec=SCH_ORG, lw=0.45, zorder=5))
    ax_a.text(91.75, 19.3, 'Train', fontsize=6.0, color=BLK, ha='center', va='center', zorder=6)
    ax_a.text(102.0, 19.3, 'Val', fontsize=6.0, fontweight='bold', color='white', ha='center', va='center', zorder=6)
    ax_a.text(94.75, 13.0, r'Tune $C^*$ per model', fontsize=6.0, color=BLK, ha='center', va='center', zorder=5)

    ortho_path(ax_a, [(107.5, 19.0), (112.5, 19.0)], col=SCH_ORG, lw=0.95)

    shadow_card(ax_a, 113.0, 10.2, 25.5, 17.5, 'white', SCH_ORG, lw=0.80, rad=1.6, shadow=True, zorder=3)
    ax_a.text(125.75, 24.8, 'Select C*, then refit', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=4)
    xs_cv = np.linspace(116.0, 135.2, 30)
    t_cv = np.linspace(-1, 1, 30)
    ys_cv = 12.2 + 7.2 * np.exp(-2.1 * (t_cv - 0.12) ** 2)
    ax_a.plot(xs_cv, ys_cv, color=SCH_ORG, lw=1.15, zorder=5)
    idx_pk = np.argmax(ys_cv)
    ax_a.plot([xs_cv[idx_pk], xs_cv[idx_pk]], [11.6, ys_cv[idx_pk]], color=SCH_ORG, lw=0.65, ls='--', zorder=4)
    ax_a.scatter([xs_cv[idx_pk]], [ys_cv[idx_pk]], s=14, color=SCH_ORG, edgecolor=BLK, lw=0.45, zorder=6)
    ax_a.text(xs_cv[idx_pk] + 1.6, ys_cv[idx_pk] + 0.6, 'C*', fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center', zorder=6)

    # Stage 4: Held-Out Comparison Module (Grounded Warm Sage-Olive Green + Gold highlight)
    ortho_path(ax_a, [(141.1, 49.2), (146.5, 49.2)], col=SCH_BLU, lw=1.05)
    ortho_path(ax_a, [(141.1, 19.0), (146.5, 19.0)], col=SCH_ORG, lw=1.05)

    shadow_card(ax_a, 146.9, 6.5, 31.8, 58.0, SCH_GRN_BG, SCH_GRN, lw=0.95, rad=2.0, ls='--', shadow=False, zorder=1)
    ax_a.text(162.8, 61.5, 'Held-Out Evaluation', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')

    shadow_card(ax_a, 149.4, 41.2, 26.8, 16.5, 'white', SCH_BLU, lw=0.80, rad=1.4, shadow=True, zorder=3)
    ax_a.text(162.8, 54.4, 'Fixed gap (ΔF)', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=4)
    ax_a.text(151.8, 49.2, 'A', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=4)
    ax_a.add_patch(Rectangle((153.8, 48.0), 19.0, 2.4, fc=SCH_BLU, ec='none', zorder=4))
    ax_a.text(151.8, 44.6, 'B', fontsize=6.0, color=BLK, ha='center', va='center', zorder=4)
    ax_a.add_patch(Rectangle((153.8, 43.4), 12.6, 2.4, fc='#CFD6DE', ec='none', zorder=4))

    shadow_card(ax_a, 149.4, 21.8, 26.8, 16.5, 'white', SCH_ORG, lw=0.80, rad=1.4, shadow=True, zorder=3)
    ax_a.text(162.8, 35.0, 'Tuned gap (ΔT)', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=4)
    ax_a.text(151.8, 29.8, 'A', fontsize=6.0, color=BLK, ha='center', va='center', zorder=4)
    ax_a.add_patch(Rectangle((153.8, 28.6), 12.6, 2.4, fc='#CFD6DE', ec='none', zorder=4))
    ax_a.text(151.8, 25.2, 'B', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=4)
    ax_a.add_patch(Rectangle((153.8, 24.0), 19.0, 2.4, fc=SCH_ORG, ec='none', zorder=4))

    shadow_card(ax_a, 149.4, 9.2, 26.8, 9.8, SCH_GLD_BG, SCH_GLD, lw=0.80, rad=1.3, shadow=False, zorder=3)
    ax_a.text(162.8, 14.1, 'Same test items\nCompare winner & lead', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', linespacing=1.15, zorder=4)

    # --- Panel b: Banking77 (matched 6 pp scale: 77–83%) ---
    panel_title(fig, 0.014, 0.478, 'b', 'Banking77: the winner switches')
    ax_b = fig.add_axes([0.072, 0.095, 0.395, 0.325])
    ax_b.plot([0, 1], [b_sim_f, b_sim_t], color=BLK, lw=1.35, ls='-', zorder=2)
    ax_b.plot([0, 1], [b_lab_f, b_lab_t], color=NEUTRAL, lw=1.35, ls='--', zorder=2)
    ax_b.scatter([0, 0], [b_sim_f, b_lab_f], s=36, marker='o', color=BLUE, edgecolor=BLK, lw=0.5, zorder=4)
    ax_b.scatter([1, 1], [b_sim_t, b_lab_t], s=36, marker='s', color=CORAL, edgecolor=BLK, lw=0.5, zorder=4)

    ax_b.text(-0.07, b_sim_f, f'SimCSE-U {b_sim_f:.2f}', fontsize=6.0, fontweight='bold', color=BLK, ha='right', va='center')
    ax_b.text(-0.07, b_lab_f, f'LaBSE {b_lab_f:.2f}', fontsize=6.0, color=BLK, ha='right', va='center')
    ax_b.text(1.07, b_lab_t, f'{b_lab_t:.2f} LaBSE', fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center')
    ax_b.text(1.07, b_sim_t, f'{b_sim_t:.2f} SimCSE-U', fontsize=6.0, color=BLK, ha='left', va='center')

    ax_b.set_xlim(-0.72, 1.65)
    ax_b.set_ylim(76.7, 83.4)
    ax_b.set_yticks([77, 79, 81, 83])
    ax_b.set_yticklabels(['77', '79', '81', '83'], fontsize=7.0, color=BLK)
    ax_b.set_ylabel('Test accuracy (%)', fontsize=7.0, color=BLK, labelpad=3)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(['Fixed (C = 1)', 'Validation-tuned'], fontsize=7.0, fontweight='bold')
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    for yv in [77, 79, 81, 83]:
        ax_b.axhline(yv, color='#EEF2F6', lw=0.5, zorder=0)

    # --- Panel c: CLINC150 (matched 6 pp scale: 89–95%) ---
    panel_title(fig, 0.514, 0.478, 'c', 'CLINC150: the lead narrows')
    ax_c = fig.add_axes([0.572, 0.095, 0.395, 0.325])
    ax_c.plot([0, 1], [c_mpn_f, c_mpn_t], color=BLK, lw=1.35, ls='-', zorder=2)
    ax_c.plot([0, 1], [c_gtr_f, c_gtr_t], color=NEUTRAL, lw=1.35, ls='--', zorder=2)
    ax_c.scatter([0, 0], [c_mpn_f, c_gtr_f], s=36, marker='o', color=BLUE, edgecolor=BLK, lw=0.5, zorder=4)
    ax_c.scatter([1, 1], [c_mpn_t, c_gtr_t], s=36, marker='s', color=CORAL, edgecolor=BLK, lw=0.5, zorder=4)

    ax_c.text(-0.07, c_mpn_f, f'MPNet {c_mpn_f:.2f}', fontsize=6.0, fontweight='bold', color=BLK, ha='right', va='center')
    ax_c.text(-0.07, c_gtr_f, f'GTR {c_gtr_f:.2f}', fontsize=6.0, color=BLK, ha='right', va='center')
    ax_c.annotate(f'{c_mpn_t:.2f} MPNet', xy=(1.03, c_mpn_t), xytext=(1.12, 94.38),
                  fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center',
                  arrowprops=dict(arrowstyle='-', color=BLK, lw=0.6))
    ax_c.annotate(f'{c_gtr_t:.2f} GTR', xy=(1.03, c_gtr_t), xytext=(1.12, 93.15),
                  fontsize=6.0, color=BLK, ha='left', va='center',
                  arrowprops=dict(arrowstyle='-', color=BLK, lw=0.6))

    ax_c.set_xlim(-0.72, 1.65)
    ax_c.set_ylim(88.7, 95.4)
    ax_c.set_yticks([89, 91, 93, 95])
    ax_c.set_yticklabels(['89', '91', '93', '95'], fontsize=7.0, color=BLK)
    ax_c.set_ylabel('Test accuracy (%)', fontsize=7.0, color=BLK, labelpad=3)
    ax_c.set_xticks([0, 1])
    ax_c.set_xticklabels(['Fixed (C = 1)', 'Validation-tuned'], fontsize=7.0, fontweight='bold')
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)
    for yv in [89, 91, 93, 95]:
        ax_c.axhline(yv, color='#EEF2F6', lw=0.5, zorder=0)

    save_both(fig, 'Fig1_NMI_Polished')


# ==============================================================================
# FIGURE 2: 420-pair panorama, counts & CIFAR-100 vision CIs (183 mm x 132 mm)
# ==============================================================================
def build_fig2():
    c420 = pd.read_csv(SRC / 'complete_420.csv', encoding='utf-8-sig')
    c_img = pd.read_csv(SRC / 'supp_fig2c_cifar100_gain_ci95.csv', encoding='utf-8-sig')
    d_mat = pd.read_csv(FIG2D_DIR / 'Fig2d_matrix_pp.csv', encoding='utf-8-sig')
    d_det = pd.read_csv(FIG2D_DIR / 'Fig2d_detected_1_or_0.csv', encoding='utf-8-sig')

    # Native 4-panel Fig. 2 (183 x 176 mm, within NMI 225 mm max page height)
    fig = plt.figure(figsize=(183 * MM, 176 * MM), facecolor='white')

    # --- Panel a: 420-pair panorama across 10 tasks ---
    panel_title(fig, 0.014, 0.986, 'a', 'Pairwise accuracy-gap changes across 420 comparisons (10 tasks)')

    ct = (
        c420.assign(
            gap_same=(c420.changed_gap) & (~c420.changed_sign),
            gap_flip=(c420.changed_gap) & (c420.changed_sign),
            flip_only=(~c420.changed_gap) & (c420.changed_sign),
            neither=(~c420.changed_gap) & (~c420.changed_sign),
        )
        .groupby('task')
        .agg(n=('changed_gap', 'size'), gap_same=('gap_same', 'sum'), gap_flip=('gap_flip', 'sum'),
             flip_only=('flip_only', 'sum'), neither=('neither', 'sum'),
             gap_changed=('changed_gap', 'sum'), flips=('changed_sign', 'sum'))
    )
    tasks = ['Banking77', 'CLINC150', 'MassiveIntent', 'CIFAR100coarse',
             'MassiveScenario', 'Emotion', 'TweetSentimentExtraction',
             'MTOPDomain', 'AmazonCounterfactual', 'Imdb']
    name_map = {
        'Banking77': 'Banking77', 'CLINC150': 'CLINC150', 'MassiveIntent': 'MassiveIntent',
        'CIFAR100coarse': 'CIFAR-100 coarse (vision)', 'MassiveScenario': 'MassiveScenario',
        'Emotion': 'Emotion', 'TweetSentimentExtraction': 'Tweet sentiment',
        'MTOPDomain': 'MTOPDomain', 'AmazonCounterfactual': 'Amazon CF', 'Imdb': 'IMDb',
    }

    ax_a = fig.add_axes([0.205, 0.625, 0.720, 0.295])
    col_map = {'gap_same': TEAL, 'gap_flip': PURPLE, 'flip_only': AMBER, 'neither': GRAY}
    n_t = len(tasks)

    for idx, tname in enumerate(tasks):
        y = n_t - 1 - idx
        row = ct.loc[tname]
        seq = (['gap_same'] * int(row.gap_same)
               + ['gap_flip'] * int(row.gap_flip)
               + ['flip_only'] * int(row.flip_only)
               + ['neither'] * int(row.neither))
        for j, k in enumerate(seq):
            ax_a.add_patch(Rectangle((j + 0.08, y - 0.32), 0.78, 0.64, fc=col_map[k], ec='white', lw=0.35))
        ax_a.text(47.8, y, f'{int(row.gap_changed)} / {int(row.n)}', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')
        ax_a.text(53.0, y, f'{int(row.flips)}', fontsize=6.0, color=BLK, ha='center', va='center')

    ax_a.text(47.8, n_t - 0.30, 'Gap changed', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='bottom')
    ax_a.text(53.0, n_t - 0.30, 'Flips', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='bottom')

    ax_a.set_xlim(-0.3, 55.4)
    ax_a.set_ylim(-0.6, n_t - 0.3)
    ax_a.set_yticks(np.arange(n_t))
    ax_a.set_yticklabels([name_map[t] for t in reversed(tasks)], fontsize=7.0, color=BLK)
    ax_a.set_xticks([])
    for sp in ['top', 'right', 'bottom', 'left']:
        ax_a.spines[sp].set_visible(False)
    ax_a.tick_params(axis='y', length=0, pad=5)

    leg_h = [
        Rectangle((0, 0), 1, 1, fc=TEAL, ec='none', label=f'Gap shift only ({int(ct.gap_same.sum())})'),
        Rectangle((0, 0), 1, 1, fc=PURPLE, ec='none', label=f'Both ({int(ct.gap_flip.sum())})'),
        Rectangle((0, 0), 1, 1, fc=AMBER, ec='none', label=f'Switch only ({int(ct.flip_only.sum())})'),
        Rectangle((0, 0), 1, 1, fc=GRAY, ec='none', label=f'Neither detected ({int(ct.neither.sum())})'),
    ]
    ax_a.legend(handles=leg_h, loc='lower left', bbox_to_anchor=(-0.22, 1.03),
                ncol=4, frameon=False, fontsize=6.0, handlelength=0.95, handleheight=0.85,
                handletextpad=0.45, columnspacing=1.5)

    # --- Panel b: Standard vertical stacked bar chart (Purple 13 aligned at bottom) ---
    panel_title(fig, 0.014, 0.585, 'b', 'Two ways to count a change')
    ax_b = fig.add_axes([0.072, 0.362, 0.340, 0.192])

    n_same, n_both, n_only = int(ct.gap_same.sum()), int(ct.gap_flip.sum()), int(ct.flip_only.sum())
    n_tot_gap, n_tot_flip = n_same + n_both, n_both + n_only

    for yv in [30, 60, 90, 120]:
        ax_b.axhline(yv, color='#EEF2F6', lw=0.5, zorder=0)

    bw = 0.42
    ax_b.bar(0, n_both, width=bw, color=PURPLE, edgecolor=BLK, lw=0.5, zorder=3, label='Both (same 13)')
    ax_b.bar(0, n_same, bottom=n_both, width=bw, color=TEAL, edgecolor=BLK, lw=0.5, zorder=3, label='Gap shift only')
    ax_b.text(0, n_both / 2.0, f'{n_both}', fontsize=6.0, fontweight='bold', color='white', ha='center', va='center', zorder=4)
    ax_b.text(0, n_both + n_same / 2.0, f'{n_same}', fontsize=6.0, fontweight='bold', color='white', ha='center', va='center', zorder=4)
    ax_b.text(0, n_tot_gap + 3.2, f'{n_tot_gap}', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='bottom', zorder=4)

    ax_b.bar(1, n_both, width=bw, color=PURPLE, edgecolor=BLK, lw=0.5, zorder=3)
    ax_b.bar(1, n_only, bottom=n_both, width=bw, color=AMBER, edgecolor=BLK, lw=0.5, zorder=3, label='Switch only')
    ax_b.text(1, n_both / 2.0, f'{n_both}', fontsize=6.0, fontweight='bold', color='white', ha='center', va='center', zorder=4)
    ax_b.text(1, n_both + n_only / 2.0, f'{n_only}', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=4)
    ax_b.text(1, n_tot_flip + 3.2, f'{n_tot_flip}', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='bottom', zorder=4)

    ax_b.set_xlim(-0.55, 1.55)
    ax_b.set_ylim(0, 128)
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(['Gap changed', 'Rank switched'], fontsize=7.0, color=BLK)
    ax_b.set_yticks([0, 30, 60, 90, 120])
    ax_b.set_yticklabels(['0', '30', '60', '90', '120'], fontsize=7.0, color=BLK)
    ax_b.set_ylabel('Number of pairs (of 420)', fontsize=7.0, color=BLK, labelpad=3)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.legend(loc='upper right', frameon=False, fontsize=6.0, handlelength=0.9, handletextpad=0.4, borderaxespad=0.4)

    # --- Panel c: CIFAR-100 coarse lollipop + 95% crossed CIs ---
    panel_title(fig, 0.460, 0.585, 'c', 'Unit-length image vectors respond differently (CIFAR-100)')
    c_img = c_img.sort_values('R_gain_pp', ascending=True).reset_index(drop=True)
    ax_c = fig.add_axes([0.562, 0.362, 0.355, 0.192])
    ax_c.axvline(0, color=BLK, lw=0.75, ls='--', zorder=1)
    for xv in [1, 2, 3, 4, 5]:
        ax_c.axvline(xv, color='#EEF2F6', lw=0.5, zorder=0)

    yc = np.arange(len(c_img))
    for i, r in c_img.iterrows():
        est, lo, hi = float(r.R_gain_pp), float(r.ci95_lo), float(r.ci95_hi)
        ax_c.plot([0, est], [i, i], color=TEAL, lw=1.6, zorder=2)
        ax_c.plot([lo, hi], [i, i], color=BLK, lw=0.9, zorder=3)
        ax_c.plot([lo, lo], [i - 0.14, i + 0.14], color=BLK, lw=0.75, zorder=3)
        ax_c.plot([hi, hi], [i - 0.14, i + 0.14], color=BLK, lw=0.75, zorder=3)
        ax_c.scatter([est], [i], s=26, color=TEAL, edgecolor=BLK, lw=0.45, zorder=5)
        ax_c.text(5.55, i, f'{est:+.2f}'.replace('-', '−'),
                  fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center', clip_on=False)

    ax_c.set_xlim(-0.45, 5.4)
    ax_c.set_ylim(-0.6, len(c_img) - 0.4)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(list(c_img.display_name), fontsize=7.0, color=BLK)
    ax_c.set_xticks([0, 1, 2, 3, 4, 5])
    ax_c.set_xticklabels(['0', '1', '2', '3', '4', '5'], fontsize=7.0, color=BLK)
    ax_c.set_xlabel('Mean gain from tuning (pp, 95% crossed CI)', fontsize=7.0, color=BLK, labelpad=3)
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)

    # --- Panel d: 2024–2026 modern text encoders matrix + 0/24 vs 12/24 summary ---
    panel_title(fig, 0.014, 0.300, 'd', 'Accuracy gaps change without rank reversals among text encoders released in 2024–2026')

    tasks_d = ['Banking77', 'MassiveIntent', 'CLINC150', 'Emotion']
    pairs_d = list(d_mat['Pair'])
    vals_d = d_mat[tasks_d].to_numpy(dtype=float)
    dets_d = d_det[tasks_d].to_numpy(dtype=int)
    n_rows_d, n_cols_d = vals_d.shape
    n_det_tot = int(dets_d.sum())
    n_all_tot = int(dets_d.size)

    # Legend / unit header row for Panel d
    ax_d_leg = fig.add_axes([0.014, 0.254, 0.720, 0.025])
    ax_d_leg.set_xlim(0, 100)
    ax_d_leg.set_ylim(0, 10)
    ax_d_leg.axis('off')
    ax_d_leg.text(3.4, 5.0, 'Absolute change in accuracy gap (pp)', fontsize=6.0, color=BLK, ha='left', va='center')
    ax_d_leg.add_patch(Rectangle((40.5, 2.3), 2.1, 5.4, fc=TEAL, ec='none'))
    ax_d_leg.text(43.5, 5.0, 'Gap change detected', fontsize=6.0, color=BLK, ha='left', va='center')
    ax_d_leg.add_patch(Rectangle((65.5, 2.3), 2.1, 5.4, fc=GRAY, ec='none'))
    ax_d_leg.text(68.5, 5.0, 'No change detected', fontsize=6.0, color=BLK, ha='left', va='center')

    # Left: 6x4 discrete tile heatmap (pure graphical matrix, no table rules)
    ax_d = fig.add_axes([0.242, 0.036, 0.435, 0.190])
    for r in range(n_rows_d):
        y = n_rows_d - 1 - r
        for c in range(n_cols_d):
            is_sig = dets_d[r, c] == 1
            fc = TEAL if is_sig else GRAY
            tc = 'white' if is_sig else BLK
            fw = 'bold' if is_sig else 'normal'
            ax_d.add_patch(Rectangle((c, y), 1.0, 1.0, fc=fc, ec='white', lw=1.4, zorder=2))
            ax_d.text(c + 0.5, y + 0.5, f'{vals_d[r, c]:.2f}', fontsize=6.0, fontweight=fw,
                      color=tc, ha='center', va='center', zorder=3)

    ax_d.text(-0.10, n_rows_d + 0.24, 'Encoder pair', fontsize=7.0, fontweight='bold', color=BLK, ha='right', va='bottom')
    for c, tname in enumerate(tasks_d):
        ax_d.text(c + 0.5, n_rows_d + 0.24, tname, fontsize=7.0, fontweight='bold', color=BLK, ha='center', va='bottom')

    ax_d.set_xlim(0, n_cols_d)
    ax_d.set_ylim(0, n_rows_d)
    ax_d.set_yticks(np.arange(n_rows_d) + 0.5)
    ax_d.set_yticklabels(list(reversed(pairs_d)), fontsize=7.0, color=BLK)
    ax_d.set_xticks([])
    for sp in ['top', 'right', 'bottom', 'left']:
        ax_d.spines[sp].set_visible(False)
    ax_d.tick_params(axis='y', length=0, pad=5)

    # Right: compact open-axis horizontal bar chart by task (Option 2)
    ax_db = fig.add_axes([0.785, 0.056, 0.178, 0.158])
    col_dets = [int(dets_d[:, c].sum()) for c in range(n_cols_d)]
    yb = np.arange(n_cols_d)[::-1]
    ax_db.barh(yb, col_dets, height=0.56, color=TEAL, edgecolor=BLK, linewidth=0.55, zorder=3)
    for yi, cnt in zip(yb, col_dets):
        ax_db.text(cnt + 0.22, yi, f'{cnt}/{n_rows_d}', fontsize=6.0, fontweight='bold',
                   color=BLK, ha='left', va='center', clip_on=False)

    ax_db.set_xlim(0, 6.2)
    ax_db.set_ylim(-0.55, n_cols_d - 0.45)
    ax_db.set_yticks(yb)
    ax_db.set_yticklabels(tasks_d, fontsize=7.0, color=BLK)
    ax_db.set_xticks([0, 2, 4, 6])
    ax_db.set_xticklabels(['0', '2', '4', '6'], fontsize=7.0, color=BLK)
    ax_db.set_xlabel('Detected pairs (of 6)', fontsize=7.0, color=BLK, labelpad=3)
    ax_db.xaxis.grid(True, color='#E2E8F0', lw=0.5, zorder=0)
    ax_db.set_axisbelow(True)
    ax_db.spines['top'].set_visible(False)
    ax_db.spines['right'].set_visible(False)
    ax_db.set_title(f'Detected: {n_det_tot}/{n_all_tot}  |  Flips: 0/{n_all_tot}',
                    fontsize=6.0, fontweight='bold', color=BLK, loc='left', pad=6)

    save_both(fig, 'Fig2_NMI_Polished')


# ==============================================================================
# FIGURE 3: Reproducible opposite winners & resampling decomposition (183 x 134 mm)
# ==============================================================================
def build_fig3():
    s360 = pd.read_csv(SRC / 'sec1_mteb_360pairs_master.csv', encoding='utf-8-sig')
    cf = pd.read_csv(SRC / 'sec1b_mteb_bootstrap_10000.csv', encoding='utf-8-sig').set_index('slice')
    b_raw = pd.read_csv(SRC / 'supp_fig3c_banking77_80draws_gaps.csv', encoding='utf-8-sig')
    b_mean = pd.read_csv(SRC / 'supp_fig3c_banking77_8batch_means.csv', encoding='utf-8-sig')
    b1_sum = pd.read_csv(SRC / 'b1_80draws_confirmation_summary.csv', encoding='utf-8-sig')

    def txtask(x):
        return (x.replace('Classification', '')
                 .replace('Imdb', 'IMDb')
                 .replace('AmazonCounterfactual', 'Amazon CF')
                 .replace('TweetSentimentExtraction', 'Tweet sentiment'))

    fig = plt.figure(figsize=(183 * MM, 134 * MM), facecolor='white')

    # --- Panel a: 8 x 45 reversal matrix ---
    panel_title(fig, 0.014, 0.982, 'a', 'Historical MTEB replay (360 pairs)')
    ax_a = fig.add_axes([0.145, 0.575, 0.335, 0.310])
    d_task = s360.groupby('task').agg(f=('flip_PW', 'sum'), q=('both1_PW', 'sum')).sort_values('f', ascending=False)
    n_t = len(d_task)
    for r_i, (tname, row) in enumerate(d_task.iterrows()):
        y = n_t - 1 - r_i
        fcnt, qcnt = int(row.f), int(row.q)
        for j in range(45):
            col = PURPLE if j < qcnt else (PURPLE_LT if j < fcnt else GRAY)
            ax_a.add_patch(Rectangle((j + 0.1, y - 0.31), 0.78, 0.62, fc=col, ec='white', lw=0.25))
        ax_a.text(46.2, y, f'{fcnt}', fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center')

    ax_a.set_xlim(-0.3, 49.0)
    ax_a.set_ylim(-0.6, n_t - 0.3)
    ax_a.set_yticks(np.arange(n_t))
    ax_a.set_yticklabels([txtask(t) for t in reversed(d_task.index)], fontsize=7.0, color=BLK)
    ax_a.set_xticks([0, 15, 30, 45])
    ax_a.set_xticklabels(['0', '15', '30', '45'], fontsize=7.0, color=BLK)
    ax_a.set_xlabel('Pairs per task (30/360 reversed; 5 both ≥1 pp)', fontsize=7.0, color=BLK, labelpad=3)
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)
    ax_a.spines['left'].set_visible(False)
    ax_a.tick_params(axis='y', length=0, pad=3)

    leg_a = [
        Rectangle((0, 0), 1, 1, fc=PURPLE, ec='none', label='Both ≥1 pp (5)'),
        Rectangle((0, 0), 1, 1, fc=PURPLE_LT, ec='none', label='Other flip (25)'),
        Rectangle((0, 0), 1, 1, fc=GRAY, ec='none', label='Same / tie (330)'),
    ]
    ax_a.legend(handles=leg_a, loc='lower left', bbox_to_anchor=(-0.34, 1.02),
                ncol=3, frameon=False, fontsize=6.0, handlelength=0.85, handletextpad=0.35, columnspacing=0.8)

    # --- Panel b: Linked resampling bars + mini extra-reversal CI forest ---
    panel_title(fig, 0.515, 0.982, 'b', 'Resampling vs protocol switch (0.1 to <2 pp)')
    ax_b_bar = fig.add_axes([0.642, 0.575, 0.165, 0.285])
    ax_b_ci = fig.add_axes([0.832, 0.575, 0.148, 0.285])

    slices = [
        ('numA_all_close', 'All 6 tasks\n(34 pairs)'),
        ('numA_all_close_omit_Bank_MassI', 'Excl. Banking77 &\nMassiveIntent (17)'),
    ]
    yp = [1.0, 0.0]
    for idx, (sk, slab) in enumerate(slices):
        dr = cf.loc[sk]
        yc = yp[idx]
        ax_b_bar.barh(yc + 0.18, dr.R2_pct, height=0.28, color=BLUE, edgecolor=BLK, lw=0.45,
                      label='Resample' if idx == 0 else None, zorder=2)
        ax_b_bar.barh(yc - 0.18, dr.R4_pct, height=0.28, color=CORAL, edgecolor=BLK, lw=0.45,
                      label='Resample + tune' if idx == 0 else None, zorder=2)
        ax_b_bar.text(dr.R2_pct + 0.6, yc + 0.18, f'{dr.R2_pct:.1f}%', fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center')
        ax_b_bar.text(dr.R4_pct + 0.6, yc - 0.18, f'{dr.R4_pct:.1f}%', fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center')

    ax_b_bar.set_xlim(0, 24.5)
    ax_b_bar.set_ylim(-0.55, 1.55)
    ax_b_bar.set_yticks(yp)
    ax_b_bar.set_yticklabels([x[1] for x in slices], fontsize=7.0, color=BLK, linespacing=1.15)
    ax_b_bar.set_xticks([0, 10, 20])
    ax_b_bar.set_xticklabels(['0', '10', '20'], fontsize=7.0, color=BLK)
    ax_b_bar.set_xlabel('Reversal rate (%)', fontsize=7.0, color=BLK, labelpad=3)
    ax_b_bar.spines['top'].set_visible(False)
    ax_b_bar.spines['right'].set_visible(False)
    ax_b_bar.legend(loc='lower left', bbox_to_anchor=(-0.05, 1.03), ncol=2, frameon=False,
                    fontsize=6.0, handlelength=0.9, handletextpad=0.35, columnspacing=0.8)

    ax_b_ci.axvline(0, color=BLK, lw=0.75, ls='--', zorder=1)
    for idx, (sk, _) in enumerate(slices):
        dr = cf.loc[sk]
        yc = yp[idx]
        est, lo, hi = float(dr.extra_R4_R2_pp), float(dr.boot_R4_R2_lo), float(dr.boot_R4_R2_hi)
        col = TEAL if lo > 0 else NEUTRAL_LT
        ax_b_ci.plot([lo, hi], [yc, yc], color=BLK, lw=1.0, zorder=3)
        ax_b_ci.plot([lo, lo], [yc - 0.09, yc + 0.09], color=BLK, lw=0.8, zorder=3)
        ax_b_ci.plot([hi, hi], [yc - 0.09, yc + 0.09], color=BLK, lw=0.8, zorder=3)
        ax_b_ci.scatter([est], [yc], s=26, color=col, edgecolor=BLK, lw=0.45, zorder=5)
        tx = f'{est:+.2f}'.replace('-', '−')
        ax_b_ci.text(est if idx == 0 else 1.4, yc + 0.24, tx, fontsize=6.0, fontweight='bold', color=BLK,
                     ha='center' if idx == 0 else 'left', va='bottom',
                     bbox=dict(fc='white', ec='none', pad=0.3))

    ax_b_ci.set_xlim(-5.0, 21.5)
    ax_b_ci.set_ylim(-0.55, 1.55)
    ax_b_ci.set_yticks(yp)
    ax_b_ci.set_yticklabels(['', ''])
    ax_b_ci.set_xticks([0, 10, 20])
    ax_b_ci.set_xticklabels(['0', '10', '20'], fontsize=7.0, color=BLK)
    ax_b_ci.set_xlabel('Excess reversal (pp, 95% CI)', fontsize=7.0, color=BLK, labelpad=3)
    ax_b_ci.spines['top'].set_visible(False)
    ax_b_ci.spines['right'].set_visible(False)

    # --- Panel c: Banking77 8 batches dumbbell + 80 faint individual draws ---
    panel_title(fig, 0.014, 0.468, 'c', 'Banking77 across eight batches of ten draws')
    ax_c = fig.add_axes([0.075, 0.095, 0.415, 0.305])
    ax_c.axvline(0, color=BLK, lw=0.75, ls='--', zorder=1)
    for xv in [-4, -2, 2, 4, 6]:
        ax_c.axvline(xv, color='#EEF2F6', lw=0.5, zorder=0)

    rng_j = np.random.default_rng(42)
    for _, row in b_mean.iterrows():
        b_id = int(row.batch_1_to_8)
        sub = b_raw[b_raw.batch_1_to_8 == b_id]
        jy = rng_j.uniform(-0.18, 0.18, size=len(sub))
        ax_c.scatter(sub.gap_fixed_pp, b_id + jy, s=7.0, marker='o', color=BLUE, alpha=0.26, edgecolors='none', zorder=2)
        ax_c.scatter(sub.gap_tuned_pp, b_id + jy, s=7.0, marker='s', color=CORAL, alpha=0.26, edgecolors='none', zorder=2)
        ax_c.plot([row.gap_tuned_pp, row.gap_fixed_pp], [b_id, b_id], color=SLATE_DK, lw=1.0, zorder=3)
        ax_c.scatter([row.gap_fixed_pp], [b_id], s=30, marker='o', color=BLUE, edgecolor=BLK, lw=0.45, zorder=5)
        ax_c.scatter([row.gap_tuned_pp], [b_id], s=30, marker='s', color=CORAL, edgecolor=BLK, lw=0.45, zorder=5)

    ax_c.text(-0.25, 0.12, '← LaBSE leads', fontsize=6.0, color=BLK, ha='right', va='center')
    ax_c.text(0.25, 0.12, 'SimCSE-U leads →', fontsize=6.0, color=BLK, ha='left', va='center')

    ax_c.set_xlim(-4.4, 6.4)
    ax_c.set_ylim(8.65, -0.35)
    ax_c.set_yticks(np.arange(1, 9))
    ax_c.set_yticklabels([str(i) for i in range(1, 9)], fontsize=7.0, color=BLK)
    ax_c.set_xticks([-4, -2, 0, 2, 4, 6])
    ax_c.set_xticklabels(['−4', '−2', '0', '2', '4', '6'], fontsize=7.0, color=BLK)
    ax_c.set_ylabel('Batch', fontsize=7.0, color=BLK, labelpad=3)
    ax_c.set_xlabel('SimCSE-U minus LaBSE accuracy (pp)', fontsize=7.0, color=BLK, labelpad=3)
    for sp in ['top', 'right', 'bottom', 'left']:
        ax_c.spines[sp].set_visible(True)

    leg_c = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor=BLUE, markeredgecolor=BLK, markeredgewidth=0.45, markersize=5.0, label='Fixed at C = 1'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor=CORAL, markeredgecolor=BLK, markeredgewidth=0.45, markersize=4.8, label='Tuned by 4-fold CV'),
    ]
    ax_c.legend(handles=leg_c, loc='lower left', bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False, fontsize=6.0, columnspacing=1.2)

    # --- Panel d: Opposite winners in 80 new draws ---
    panel_title(fig, 0.535, 0.468, 'd', 'Opposite winners in 80 new draws')
    ax_d = fig.add_axes([0.558, 0.095, 0.305, 0.305])
    prim = b1_sum[b1_sum.pair_type == 'PRIMARY_LOCKED'].copy().reset_index(drop=True)
    pair_labels = [
        'Banking77 · SimCSE-U vs LaBSE',
        'MassiveIntent · Contriever vs GTR',
        'Banking77 · Contriever vs GTR',
    ]
    yd = [2.0, 1.0, 0.0]
    for idx, row in prim.iterrows():
        y = yd[idx]
        k = int(row.k_opp_PtoW)
        pct = 100.0 * k / 80.0
        passed = int(row.pass_k69) == 1
        fc = PURPLE if passed else PURPLE_LT
        ec = BLK if passed else PURPLE
        ax_d.barh(y, k, height=0.38, color=fc, edgecolor=ec, lw=0.6, zorder=2)
        ax_d.text(1.8, y + 0.28, pair_labels[idx], fontsize=7.0, fontweight='bold', color=BLK, ha='left', va='bottom')
        ax_d.text(83.0, y, f'{k}/80 ({pct:.0f}%)', fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center')

    ax_d.axvline(69, color=BLK, lw=0.85, ls='--', zorder=4)
    ax_d.text(69, 2.82, 'Prespecified threshold (69/80)', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='bottom', clip_on=False)

    ax_d.set_xlim(0, 82)
    ax_d.set_ylim(-0.55, 2.72)
    ax_d.set_yticks([])
    ax_d.set_xticks([0, 20, 40, 60, 80])
    ax_d.set_xticklabels(['0', '20', '40', '60', '80'], fontsize=7.0, color=BLK)
    ax_d.set_xlabel('Draws with opposite winners (of 80)', fontsize=7.0, color=BLK, labelpad=3)
    for sp in ['top', 'right', 'bottom', 'left']:
        ax_d.spines[sp].set_visible(True)

    save_both(fig, 'Fig3_NMI_Polished')


if __name__ == '__main__':
    build_fig1()
    build_fig2()
    build_fig3()
