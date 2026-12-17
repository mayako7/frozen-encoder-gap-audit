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

BLUE = '#2B6CB0'
BLUE_FILL = '#EBF4FF'
CORAL = '#D95F3B'
CORAL_FILL = '#FFF1EC'
TEAL = '#1F8A70'
TEAL_FILL = '#E8F6F2'
PURPLE = '#6B4C9A'
PURPLE_LT = '#B49FD3'
PURPLE_FILL = '#F3EFFA'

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


def draw_iso_tensor(ax, x0, y0, base_col=NEUTRAL, seed=1, n_slices=3, w=5.8, h=8.2, dx=1.5, dy=0.85, shear=1.5):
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
# FIGURE 4: Mechanism of scale sensitivity (183 mm x 126 mm)
# ==============================================================================
def build_fig4():
    a = pd.read_csv(SRC / 'a2_a3_nomic_pr5992_3layer_replay.csv', encoding='utf-8-sig')
    a = a.sort_values('post_minus_pre_pp', ascending=True).reset_index(drop=True)
    sc = pd.read_csv(SRC / 'supp_fig4c_massiveintent_scale_swap_clean.csv', encoding='utf-8-sig')

    def txtask(x):
        return (x.replace('Classification', '')
                 .replace('Imdb', 'IMDb')
                 .replace('AmazonCounterfactual', 'Amazon CF')
                 .replace('TweetSentimentExtraction', 'Tweet sentiment'))

    fig = plt.figure(figsize=(183 * MM, 126 * MM), facecolor='white')

    # --- Panel a: Compact, high-density mechanism schematic ---
    panel_title(fig, 0.014, 0.982, 'a', 'Mechanism of MTEB PR #5992 (nomic-embed-text-v1.5)')

    SCH_GRY_BG, SCH_GRY = '#ECEFF2', '#5B6775'
    SCH_PUR_BG, SCH_PUR = '#EAE2F3', '#5C4480'
    SCH_GRN_BG, SCH_GRN = '#DFECD5', '#4A753F'
    SCH_GLD_BG, SCH_GLD = '#FDF1CE', '#8F6817'

    ax_a = fig.add_axes([0.014, 0.535, 0.972, 0.405])
    ax_a.set_xlim(0, 180)
    ax_a.set_ylim(0, 64)
    ax_a.axis('off')

    # Stage 1: Frozen Transformer + LayerNorm + 3D Tensor
    shadow_card(ax_a, 1.5, 6.5, 29.0, 53.0, SCH_GRY_BG, SCH_GRY, lw=0.95, rad=2.0, ls='--', shadow=False, zorder=1)
    ax_a.text(16.0, 56.5, 'Nomic Embed v1.5', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')
    shadow_card(ax_a, 4.0, 44.5, 24.0, 8.2, 'white', SCH_GRY, lw=0.80, rad=1.2, shadow=True, zorder=3)
    ax_a.text(16.0, 48.6, 'LayerNorm (d = 768)', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=4)
    ortho_path(ax_a, [(16.0, 44.5), (16.0, 39.2)], col=SCH_GRY, lw=0.95)
    shadow_card(ax_a, 4.0, 9.8, 24.0, 29.0, 'white', SCH_GRY, lw=0.80, rad=1.6, shadow=True, zorder=2)
    draw_iso_tensor(ax_a, 10.6, 21.8, base_col=SCH_GRY, seed=7)
    ax_a.text(16.0, 16.5, 'Frozen vectors', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=12)
    ax_a.text(16.0, 12.6, r'$\|\mathbf{x}\|_2 \approx \sqrt{768}$', fontsize=6.0, color=BLK, ha='center', va='center', zorder=12)

    ortho_path(ax_a, [(30.5, 33.0), (34.2, 33.0), (34.2, 47.0), (38.0, 47.0)], col=SCH_PUR, lw=1.05)
    ortho_path(ax_a, [(34.2, 33.0), (34.2, 19.0), (38.0, 19.0)], col=SCH_GRN, lw=1.05)

    # Stage 2: Two parallel code paths with operator pills + unit-circle geometry
    # Top: Before PR #5992 (Muted Academic Plum)
    shadow_card(ax_a, 38.4, 34.8, 66.5, 24.7, SCH_PUR_BG, SCH_PUR, lw=0.95, rad=2.0, ls='--', shadow=False, zorder=1)
    ax_a.text(71.65, 56.6, 'Before PR #5992: extra L2 normalization', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')

    shadow_card(ax_a, 40.6, 40.5, 16.5, 11.5, 'white', SCH_PUR, lw=0.80, rad=1.3, shadow=True, zorder=3)
    ax_a.text(48.85, 48.0, 'L2 Norm', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=4)
    ax_a.text(48.85, 43.4, r'$\mathbf{x}/\|\mathbf{x}\|_2$', fontsize=6.0, color=BLK, ha='center', va='center', zorder=4)

    ortho_path(ax_a, [(57.1, 46.2), (61.2, 46.2)], col=SCH_PUR, lw=0.95)

    cx1, cy1 = 68.5, 45.2
    ax_a.add_patch(Circle((cx1, cy1), 5.8, fc='white', ec=SCH_GRY, lw=0.75, ls='--', zorder=3))
    ax_a.plot([cx1 - 6.8, cx1 + 6.8], [cy1, cy1], color='#CBD5E1', lw=0.55, zorder=3)
    ax_a.plot([cx1, cx1], [cy1 - 6.4, cy1 + 6.4], color='#CBD5E1', lw=0.55, zorder=3)
    ax_a.add_patch(FancyArrowPatch((cx1, cy1), (cx1 + 4.9, cy1 + 3.1), arrowstyle='-|>,head_length=2.8,head_width=1.6',
                                   color=SCH_PUR, lw=1.45, shrinkA=0, shrinkB=0, zorder=5))
    ax_a.text(78.2, 48.4, r'$\|\mathbf{x}\|_2 = 1$', fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center', zorder=4)
    ax_a.text(78.2, 42.6, 'Unit length,\nsame direction', fontsize=6.0, color=BLK, ha='left', va='center', linespacing=1.12, zorder=4)

    # Bottom: After PR #5992 (Warm Sage-Olive Green)
    shadow_card(ax_a, 38.4, 6.5, 66.5, 24.7, SCH_GRN_BG, SCH_GRN, lw=0.95, rad=2.0, ls='--', shadow=False, zorder=1)
    ax_a.text(71.65, 28.3, 'After PR #5992: extra L2 step removed', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')

    shadow_card(ax_a, 40.6, 12.2, 16.5, 11.5, 'white', SCH_GRN, lw=0.80, rad=1.3, shadow=True, zorder=3)
    ax_a.text(48.85, 19.7, 'No L2 Norm', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=4)
    ax_a.text(48.85, 15.1, r'$a \approx 27.7$', fontsize=6.0, color=BLK, ha='center', va='center', zorder=4)

    ortho_path(ax_a, [(57.1, 18.0), (61.2, 18.0)], col=SCH_GRN, lw=0.95)

    cx2, cy2 = 68.5, 17.0
    ax_a.add_patch(Circle((cx2, cy2), 5.8, fc='white', ec=SCH_GRY, lw=0.75, ls='--', zorder=3))
    ax_a.plot([cx2 - 6.8, cx2 + 12.5], [cy2, cy2], color='#CBD5E1', lw=0.55, zorder=3)
    ax_a.plot([cx2, cx2], [cy2 - 6.4, cy2 + 6.4], color='#CBD5E1', lw=0.55, zorder=3)
    ax_a.add_patch(FancyArrowPatch((cx2, cy2), (cx2 + 11.4, cy2 + 7.2), arrowstyle='-|>,head_length=2.8,head_width=1.6',
                                   color=SCH_GRN, lw=1.45, shrinkA=0, shrinkB=0, zorder=5))
    ax_a.text(81.5, 20.4, r'$\|\mathbf{x}\|_2 \approx 27.7$', fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center', zorder=4)
    ax_a.text(81.5, 14.4, '27.7× longer\n(not to scale)', fontsize=6.0, color=BLK, ha='left', va='center', linespacing=1.12, zorder=4)

    # Stage 3: Identical default probes
    ortho_path(ax_a, [(104.9, 47.0), (109.2, 47.0)], col=SCH_PUR, lw=0.95)
    ortho_path(ax_a, [(104.9, 19.0), (109.2, 19.0)], col=SCH_GRN, lw=0.95)

    shadow_card(ax_a, 109.6, 40.0, 21.0, 14.0, 'white', SCH_PUR, lw=0.80, rad=1.5, shadow=True, zorder=3)
    ax_a.text(120.1, 49.4, 'L2 probe', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=4)
    ax_a.text(120.1, 44.0, 'C = 1 (direct) / 768', fontsize=6.0, color=BLK, ha='center', va='center', zorder=4)

    shadow_card(ax_a, 109.6, 12.0, 21.0, 14.0, 'white', SCH_GRN, lw=0.80, rad=1.5, shadow=True, zorder=3)
    ax_a.text(120.1, 21.4, 'Default probe', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=4)
    ax_a.text(120.1, 16.0, 'L2 Logistic (C = 1)', fontsize=6.0, color=BLK, ha='center', va='center', zorder=4)

    # Stage 4: Exact Compensation Verification Module (Grounded Warm Cream-Gold)
    ortho_path(ax_a, [(130.6, 47.0), (134.5, 47.0), (134.5, 36.5), (138.0, 36.5)], col=BLK, lw=0.95)
    ortho_path(ax_a, [(130.6, 19.0), (134.5, 19.0), (134.5, 29.5), (138.0, 29.5)], col=BLK, lw=0.95)

    shadow_card(ax_a, 138.4, 6.5, 40.2, 53.0, SCH_GLD_BG, SCH_GLD, lw=0.95, rad=2.0, ls='--', shadow=False, zorder=1)
    ax_a.text(158.5, 56.5, 'Compensation Verification', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')

    shadow_card(ax_a, 141.0, 41.2, 35.0, 11.2, 'white', SCH_GLD, lw=0.80, rad=1.3, shadow=True, zorder=3)
    ax_a.text(158.5, 46.8, 'Pre-fix (C ≈ 768) vs\nPost-fix (C = 1)', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', linespacing=1.15, zorder=4)

    shadow_card(ax_a, 141.0, 25.4, 35.0, 11.2, 'white', SCH_GRY, lw=0.75, rad=1.3, shadow=False, zorder=3)
    ax_a.text(158.5, 31.0, 'Direct C = 1 → Panel b\nComp. max logit diff: 0.0013', fontsize=6.0, color=BLK, ha='center', va='center', linespacing=1.18, zorder=4)

    shadow_card(ax_a, 141.0, 9.8, 35.0, 11.4, SCH_GRN_BG, SCH_GRN, lw=0.80, rad=1.3, shadow=False, zorder=3)
    ax_a.text(158.5, 15.5, '100% label agreement\non all 8 English tasks', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', linespacing=1.18, zorder=4)

    # --- Panel b: Nomic score changes across 8 tasks ---
    panel_title(fig, 0.014, 0.492, 'b', 'Nomic score changes across eight tasks')
    ax_b = fig.add_axes([0.145, 0.095, 0.285, 0.340])
    ax_b.axvline(0, color=BLK, lw=0.75, ls='--', zorder=1)
    for xv in [-4, -2, 2, 4, 6]:
        ax_b.axvline(xv, color='#EEF2F6', lw=0.5, zorder=0)

    for i, r in a.iterrows():
        est, lo, hi = float(r.post_minus_pre_pp), float(r.ci95_lo), float(r.ci95_hi)
        col = TEAL if est > 0 else PURPLE
        ax_b.plot([lo, hi], [i, i], color=col, lw=1.15, zorder=3)
        ax_b.plot([lo, lo], [i - 0.18, i + 0.18], color=col, lw=0.9, zorder=3)
        ax_b.plot([hi, hi], [i - 0.18, i + 0.18], color=col, lw=0.9, zorder=3)
        ax_b.scatter([est], [i], s=28, color=col, edgecolor=BLK, lw=0.45, zorder=5)
        ax_b.text(7.35, i, f'{est:+.2f}'.replace('-', '−'), fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center', clip_on=False)

    ax_b.set_xlim(-5.0, 7.1)
    ax_b.text(-0.25, len(a) - 0.15, '← Lower after fix', fontsize=6.0, color=BLK, ha='right', va='center')
    ax_b.text(0.25, len(a) - 0.15, 'Higher after fix →', fontsize=6.0, color=BLK, ha='left', va='center')
    ax_b.set_ylim(-0.6, len(a) + 0.35)
    ax_b.set_yticks(np.arange(len(a)))
    ax_b.set_yticklabels([txtask(t) for t in a.task], fontsize=7.0, color=BLK)
    ax_b.set_xticks([-4, -2, 0, 2, 4, 6])
    ax_b.set_xticklabels(['−4', '−2', '0', '2', '4', '6'], fontsize=7.0, color=BLK)
    ax_b.set_xlabel('After − before fix accuracy (pp, 95% CI)', fontsize=7.0, color=BLK, labelpad=3)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)

    # --- Panel c: Controlled rescaling on MassiveIntent ---
    panel_title(fig, 0.515, 0.492, 'c', 'Rescaling reverses a comparison (MassiveIntent)')
    ax_c = fig.add_axes([0.712, 0.095, 0.215, 0.340])
    ax_c.axvline(0, color=BLK, lw=0.75, ls='--', zorder=1)
    for xv in [5, 10, 15]:
        ax_c.axvline(xv, color='#EEF2F6', lw=0.5, zorder=0)

    order_c = ['native', 'both_A', 'both_B', 'exchange']
    sc_ord = sc.set_index('condition').loc[order_c].reset_index()
    y_c = np.arange(len(sc_ord))[::-1]
    for y, r in zip(y_c, sc_ord.itertuples()):
        val = float(r.dev_A_minus_B_pp)
        col = TEAL if val > 0 else PURPLE
        ax_c.barh(y, val, height=0.52, color=col, edgecolor=BLK, lw=0.5, zorder=3)
        ax_c.text(16.0, y, f'{val:+.2f}'.replace('-', '−'), fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center', clip_on=False)

    ax_c.set_xlim(-3.2, 15.6)
    ax_c.set_ylim(-0.6, 3.6)
    ax_c.set_yticks(y_c)
    cond_map = {'native': 'Native', 'both_A': 'Both at MPNet scale', 'both_B': 'Both at SimCSE-Sup scale', 'exchange': 'Exchanged'}
    ax_c.set_yticklabels([cond_map[c] for c in sc_ord.condition], fontsize=7.0, color=BLK)
    ax_c.set_xticks([0, 5, 10, 15])
    ax_c.set_xticklabels(['0', '5', '10', '15'], fontsize=7.0, color=BLK)
    ax_c.set_xlabel('MPNet − SimCSE-Sup accuracy (pp)', fontsize=7.0, color=BLK, labelpad=3)
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)



    save_both(fig, 'Fig4_NMI_Polished')


# ==============================================================================
# FIGURE 5: Downstream value & CLINC150 prespecified external test (183 x 124 mm)
# ==============================================================================
def build_fig5():
    b3 = pd.read_csv(SRC / 'b3_downstream_user_matrix.csv', encoding='utf-8-sig').set_index('user_regime')
    c1 = pd.read_csv(SRC / 'c1_external_primary_and_scopes.csv', encoding='utf-8-sig').set_index('scope')

    def parse_ci(s):
        parts = s.strip().strip('[]').split(',')
        return float(parts[0]), float(parts[1])

    fig = plt.figure(figsize=(183 * MM, 124 * MM), facecolor='white')

    # --- Panel a: Compact, high-density dual-lab isolation protocol ---
    panel_title(fig, 0.014, 0.982, 'a', 'Separating benchmark encoder selection from downstream user refitting')

    ax_a = fig.add_axes([0.014, 0.545, 0.972, 0.395])
    ax_a.set_xlim(0, 180)
    ax_a.set_ylim(0, 62)
    ax_a.axis('off')

    SCH_GRY_BG, SCH_GRY = '#ECEFF2', '#5B6775'
    SCH_BLU_BG, SCH_BLU_IN, SCH_BLU = '#DCEAF7', '#EFF6FC', '#2B5B84'
    SCH_ORG_BG, SCH_ORG_IN, SCH_ORG = '#FBE5D6', '#FFF3EB', '#C45A2C'
    SCH_GRN_BG, SCH_GRN = '#DFECD5', '#4A753F'
    SCH_GLD_BG, SCH_GLD = '#FDF1CE', '#8F6817'

    # Left: Benchmark Lab (Dev Pool D)
    shadow_card(ax_a, 1.5, 6.0, 60.5, 51.0, SCH_GRY_BG, SCH_GRY, lw=0.95, rad=2.0, ls='--', shadow=False, zorder=1)
    ax_a.text(31.75, 53.8, 'Benchmark Lab (Dev Pool D)', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')

    shadow_card(ax_a, 4.0, 14.0, 21.5, 34.5, 'white', SCH_GRY, lw=0.80, rad=1.5, shadow=True, zorder=2)
    draw_iso_tensor(ax_a, 9.2, 29.0, base_col=SCH_GRY, seed=17, w=5.0, h=7.2, dx=1.2, dy=0.7, shear=1.3)
    ax_a.text(14.75, 22.8, 'Candidate\nencoders', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', linespacing=1.12, zorder=12)
    ax_a.text(14.75, 16.8, 'Dev splits D', fontsize=6.0, color=BLK, ha='center', va='center', zorder=12)

    ortho_path(ax_a, [(25.5, 31.2), (28.5, 31.2), (28.5, 40.8), (31.5, 40.8)], col=SCH_GRY, lw=1.0)
    ortho_path(ax_a, [(28.5, 31.2), (28.5, 21.8), (31.5, 21.8)], col=SCH_GRY, lw=1.0)

    shadow_card(ax_a, 32.0, 34.0, 27.5, 13.5, 'white', SCH_GRY, lw=0.80, rad=1.4, shadow=True, zorder=3)
    ax_a.text(45.75, 43.2, 'Selection Rule A', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')
    ax_a.text(45.75, 38.0, 'Native (b) / C = 1 (c)', fontsize=6.0, color=BLK, ha='center', va='center')

    shadow_card(ax_a, 32.0, 15.0, 27.5, 13.5, 'white', SCH_GRY, lw=0.80, rad=1.4, shadow=True, zorder=3)
    ax_a.text(45.75, 24.2, 'Selection Rule B', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')
    ax_a.text(45.75, 19.0, 'Exchanged (b) / C = 10 (c)', fontsize=6.0, color=BLK, ha='center', va='center')

    # Center: Strict Isolation Wall D ⊥ R
    ax_a.plot([79.0, 79.0], [5.5, 56.5], color=BLK, lw=1.05, ls=':', zorder=2)
    shadow_card(ax_a, 69.2, 48.5, 19.6, 8.2, 'white', SCH_GRY, lw=0.75, rad=1.2, shadow=False, zorder=5)
    ax_a.text(79.0, 52.6, r'Strict $D \perp R$', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=6)

    ortho_path(ax_a, [(62.2, 31.2), (96.0, 31.2)], col=SCH_GLD, lw=1.35)
    shadow_card(ax_a, 66.8, 34.5, 24.4, 9.5, SCH_GLD_BG, SCH_GLD, lw=0.80, rad=1.3, shadow=False, zorder=5)
    ax_a.text(79.0, 39.25, 'Encoder ID only', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', zorder=6)

    shadow_card(ax_a, 65.5, 14.5, 27.0, 10.2, 'white', SCH_GRY, lw=0.75, rad=1.2, shadow=False, zorder=5)
    ax_a.text(79.0, 19.6, 'No fitted weights\nNo dev C or D data', fontsize=6.0, color=BLK, ha='center', va='center', linespacing=1.15, zorder=6)

    # Right: Downstream User Lab (Warm Sage-Olive Green)
    shadow_card(ax_a, 96.5, 6.0, 82.0, 51.0, SCH_GRN_BG, SCH_GRN, lw=0.95, rad=2.0, ls='--', shadow=False, zorder=1)
    ax_a.text(137.5, 53.8, 'Downstream User Lab (Separate Pool R & Shared Test)', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')

    ax_a.plot([99.5, 99.5], [21.8, 40.8], color=BLK, lw=0.95, zorder=2)
    ortho_path(ax_a, [(99.5, 40.8), (103.5, 40.8)], col=SCH_BLU, lw=1.0)
    ortho_path(ax_a, [(99.5, 21.8), (103.5, 21.8)], col=SCH_ORG, lw=1.0)

    shadow_card(ax_a, 104.0, 34.0, 37.5, 13.5, 'white', SCH_BLU, lw=0.80, rad=1.4, shadow=True, zorder=3)
    ax_a.text(122.75, 43.2, 'Fixed-C User', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')
    ax_a.text(122.75, 38.0, 'Refit probe on R (fixed C)', fontsize=6.0, color=BLK, ha='center', va='center')

    shadow_card(ax_a, 104.0, 15.0, 37.5, 13.5, 'white', SCH_ORG, lw=0.80, rad=1.4, shadow=True, zorder=3)
    ax_a.text(122.75, 24.2, 'Tuned-C User', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')
    ax_a.text(122.75, 19.0, 'Refit & tune C* on R', fontsize=6.0, color=BLK, ha='center', va='center')

    ortho_path(ax_a, [(141.5, 40.8), (146.5, 40.8)], col=SCH_BLU, lw=1.0)
    ortho_path(ax_a, [(141.5, 21.8), (146.5, 21.8)], col=SCH_ORG, lw=1.0)

    shadow_card(ax_a, 147.0, 14.0, 29.0, 34.5, 'white', SCH_GRN, lw=0.80, rad=1.5, shadow=True, zorder=3)
    ax_a.text(161.5, 42.2, 'Shared Test Set', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center')
    ax_a.text(161.5, 34.0, 'Measure user gain:\nΔF vs ΔT', fontsize=6.0, color=BLK, ha='center', va='center', linespacing=1.18)
    shadow_card(ax_a, 149.2, 16.5, 24.6, 11.2, SCH_GLD_BG, SCH_GLD, lw=0.75, rad=1.0, shadow=False, zorder=4)
    ax_a.text(161.5, 22.1, r'Interaction $J$' + '\n' + r'$(\Delta_T - \Delta_F)/2$', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='center', linespacing=1.15, zorder=5)

    # --- Panel b: MassiveIntent downstream user matrix ---
    panel_title(fig, 0.014, 0.498, 'b', 'MassiveIntent: exchanged minus native selection')
    ax_b = fig.add_axes([0.145, 0.105, 0.255, 0.325])
    ax_b.axvline(0, color=BLK, lw=0.75, ls='--', zorder=1)
    for xv in [-6, -3, 3, 6]:
        ax_b.axvline(xv, color='#EEF2F6', lw=0.5, zorder=0)

    b_specs = [
        ('R_full_C0.1', 'Fixed C = 0.1\n(matches dev C)', BLUE, 'o', ''),
        ('R_full_C1.0', 'Fixed C = 1',   BLUE, 'o', ''),
        ('R_full_C10.0', 'Fixed C = 10', BLUE, 'o', ''),
        ('R_full_U_tune', 'Tuned',       CORAL, 's', ''),
    ]
    yb = [3.0, 2.0, 1.0, 0.0]
    for y, (key, lab, col, mk, note) in zip(yb, b_specs):
        row = b3.loc[key]
        est = float(row.exch_minus_nat_pp)
        lo, hi = parse_ci(row.exch_minus_nat_ci95)
        ax_b.plot([lo, hi], [y, y], color=col, lw=1.2, zorder=3)
        ax_b.plot([lo, lo], [y - 0.16, y + 0.16], color=col, lw=0.9, zorder=3)
        ax_b.plot([hi, hi], [y - 0.16, y + 0.16], color=col, lw=0.9, zorder=3)
        ax_b.scatter([est], [y], s=32, marker=mk, color=col, edgecolor=BLK, lw=0.45, zorder=5)
        ax_b.text(7.6, y, f'{est:+.2f}'.replace('-', '−'), fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center', clip_on=False)
        if note:
            ax_b.text(lo + 0.3, y - 0.36, note, fontsize=6.0, color=BLK, ha='left', va='top')

    ax_b.set_xlim(-6.2, 7.2)
    ax_b.set_ylim(-0.6, 3.6)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([x[1] for x in b_specs], fontsize=7.0, color=BLK)
    ax_b.set_xticks([-6, -3, 0, 3, 6])
    ax_b.set_xticklabels(['−6', '−3', '0', '3', '6'], fontsize=7.0, color=BLK)
    ax_b.set_xlabel('Downstream accuracy change (pp, 95% CI)', fontsize=7.0, color=BLK, labelpad=3)
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)



    # --- Panel c: CLINC150 prespecified external check (3 decimals) ---
    panel_title(fig, 0.515, 0.498, 'c', 'CLINC150: select at C = 10 vs C = 1')
    pr = c1.loc['PRIMARY_pair1_pair2_avg']
    df_est, (df_lo, df_hi) = float(pr.dF_pp), parse_ci(pr.dF_ci975)
    dt_est, (dt_lo, dt_hi) = float(pr.dT_pp), parse_ci(pr.dT_ci975)
    j_est, (j_lo, j_hi) = float(pr.J_pp), parse_ci(pr.J_ci95)

    ax_c = fig.add_axes([0.642, 0.105, 0.245, 0.325])
    ax_c.axvline(0, color=BLK, lw=0.75, ls='--', zorder=1)
    for xv in [-0.2, 0.2, 0.4, 0.6, 0.8]:
        ax_c.axvline(xv, color='#EEF2F6', lw=0.5, zorder=0)
    ax_c.axhline(0.62, color=GRAY, lw=0.7, zorder=1)

    c_rows = [
        (2.0, df_est, df_lo, df_hi, BLUE,  'o', ''),
        (1.15, dt_est, dt_lo, dt_hi, CORAL, 's', ''),
        (0.0, j_est,  j_lo,  j_hi,  TEAL,  'o', ''),
    ]
    for yc, est, lo, hi, col, mk, tag in c_rows:
        ax_c.plot([lo, hi], [yc, yc], color=col, lw=1.2, zorder=3)
        ax_c.plot([lo, lo], [yc - 0.16, yc + 0.16], color=col, lw=0.9, zorder=3)
        ax_c.plot([hi, hi], [yc - 0.16, yc + 0.16], color=col, lw=0.9, zorder=3)
        ax_c.scatter([est], [yc], s=32, marker=mk, color=col, edgecolor=BLK, lw=0.45, zorder=5)
        ax_c.text(0.84, yc, f'{est:+.3f}'.replace('-', '−'), fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center', clip_on=False)
        if tag:
            ax_c.text(hi + 0.03, yc, tag, fontsize=6.0, color=BLK, ha='left', va='center')

    ax_c.set_xlim(-0.22, 0.80)
    ax_c.set_ylim(-0.55, 2.55)
    ax_c.set_yticks([2.0, 1.15, 0.0])
    ax_c.set_yticklabels(['Fixed C = 1', 'Tuned', 'Interaction J'], fontsize=7.0, color=BLK)
    ax_c.get_yticklabels()[2].set_fontweight('bold')
    ax_c.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax_c.set_xticklabels(['−0.2', '0', '0.2', '0.4', '0.6', '0.8'], fontsize=7.0, color=BLK)
    ax_c.set_xlabel('Downstream accuracy change (pp, 97.5% / 95% CI)', fontsize=7.0, color=BLK, labelpad=3)
    ax_c.spines['top'].set_visible(False)
    ax_c.spines['right'].set_visible(False)



    save_both(fig, 'Fig5_NMI_Polished')


# ==============================================================================
# FIGURE 6: Repeating one rule, triage audit & classic statistical Fig. 6c (183 x 128 mm)
# ==============================================================================
def build_fig6():
    rep = pd.read_csv(SRC / 'supp_fig6a_repeat_deltas_ci95.csv', encoding='utf-8-sig')
    tri = pd.read_csv(SRC / 'supp_fig6b_triage_3bars.csv', encoding='utf-8-sig')
    comp = pd.read_csv(SRC / 'complete_420.csv', encoding='utf-8-sig')
    cl = comp[(comp.task == 'CLINC150') & (comp.modelA == 'mpnet_base') & (comp.modelB == 'gtr_t5_base')].iloc[0]

    fig = plt.figure(figsize=(183 * MM, 128 * MM), facecolor='white')

    # --- Panel a: Two matched y-axis repeat curves with B=12 95% CIs ---
    panel_title(fig, 0.014, 0.982, 'a', 'Repeating a single selection rule across development splits')

    leg_a = [
        Line2D([0], [0], marker='o', color=BLUE, markerfacecolor=BLUE, markeredgecolor=BLK, markeredgewidth=0.4, markersize=4.8, lw=1.3, label='Fixed user'),
        Line2D([0], [0], marker='s', color=CORAL, markerfacecolor=CORAL, markeredgecolor=BLK, markeredgewidth=0.4, markersize=4.6, lw=1.3, label='Tuned user'),
    ]
    fig.legend(handles=leg_a, loc='upper right', bbox_to_anchor=(0.982, 0.988), ncol=2, frameon=False, fontsize=6.0, columnspacing=1.2)
    fig.text(0.976, 0.938, '95% CIs shown at B = 12', fontsize=6.0, color=BLK, ha='right', va='center')

    ax_a1 = fig.add_axes([0.078, 0.565, 0.388, 0.305])
    ax_a2 = fig.add_axes([0.562, 0.565, 0.388, 0.305])

    panels_a = [
        (ax_a1, 'Banking77_SimCSE-U_vs_LaBSE_C10', 'Banking77', 'SimCSE-U vs LaBSE (C = 10)', 'Users diverge', PURPLE),
        (ax_a2, 'CLINC150_Primary2Pairs_C1', 'CLINC150', 'Two prespecified pairs (C = 1)', 'Both improve', TEAL),
    ]
    for idx_p, (ax, pkey, bold_t, sub_t, badge, bcol) in enumerate(panels_a):
        sub = rep[rep.panel == pkey].sort_values('B')
        Bs = sub.B.to_numpy(dtype=float)
        fx = sub.fixed_delta_vs_B1_pp.to_numpy(dtype=float)
        tx = sub.tuned_delta_vs_B1_pp.to_numpy(dtype=float)

        ax.axhline(0, color=BLK, lw=0.75, ls='--', zorder=1)
        for yv in [-1.5, -1.0, -0.5, 0.5, 1.0, 1.5]:
            ax.axhline(yv, color='#EEF2F6', lw=0.45, zorder=0)

        ax.plot(Bs, fx, color=BLUE, lw=1.45, zorder=3)
        ax.plot(Bs, tx, color=CORAL, lw=1.45, zorder=3)
        ax.scatter(Bs, fx, s=26, marker='o', color=BLUE, edgecolor=BLK, lw=0.4, zorder=4)
        ax.scatter(Bs, tx, s=26, marker='s', color=CORAL, edgecolor=BLK, lw=0.4, zorder=4)

        r12 = sub[sub.B == 12].iloc[0]
        f_lo, f_hi = float(r12.fixed_ci95_lo), float(r12.fixed_ci95_hi)
        t_lo, t_hi = float(r12.tuned_ci95_lo), float(r12.tuned_ci95_hi)
        ax.plot([12.0, 12.0], [f_lo, f_hi], color=BLUE, lw=1.0, zorder=2)
        ax.plot([11.75, 12.25], [f_lo, f_lo], color=BLUE, lw=0.8, zorder=2)
        ax.plot([11.75, 12.25], [f_hi, f_hi], color=BLUE, lw=0.8, zorder=2)
        ax.plot([12.0, 12.0], [t_lo, t_hi], color=CORAL, lw=1.0, zorder=2)
        ax.plot([11.75, 12.25], [t_lo, t_lo], color=CORAL, lw=0.8, zorder=2)
        ax.plot([11.75, 12.25], [t_hi, t_hi], color=CORAL, lw=0.8, zorder=2)

        ax.text(12.55, fx[-1], f'{fx[-1]:+.2f}'.replace('-', '−'), fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center')
        ax.text(12.55, tx[-1], f'{tx[-1]:+.2f}', fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center')

        ax.set_xlim(0.3, 15.0)
        ax.set_ylim(-1.98, 1.95)
        ax.set_xticks([1, 3, 6, 12])
        ax.set_xticklabels(['1', '3', '6', '12'], fontsize=7.0, color=BLK)
        ax.set_yticks([-1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5])
        ax.set_yticklabels(['−1.5', '−1.0', '−0.5', '0', '+0.5', '+1.0', '+1.5'], fontsize=7.0, color=BLK)
        if idx_p == 0:
            ax.set_ylabel('Accuracy change from one split (pp)', fontsize=7.0, color=BLK, labelpad=2.5)
        ax.set_xlabel('Development splits averaged (B)', fontsize=7.0, color=BLK, labelpad=3)
        for sp in ['top', 'right', 'bottom', 'left']:
            ax.spines[sp].set_visible(True)

        ax.text(0.0, 1.05, bold_t, transform=ax.transAxes, fontsize=8.0, fontweight='bold', color=BLK, ha='left', va='bottom')
        ax.text(0.24, 1.055, sub_t, transform=ax.transAxes, fontsize=6.0, color=BLK, ha='left', va='bottom')
        ax.text(0.99, 1.055, badge, transform=ax.transAxes, fontsize=6.0, fontweight='bold', color=BLK, ha='right', va='bottom')

    # --- Panel b: 3-bar retrospective triage chart ---
    panel_title(fig, 0.014, 0.458, 'b', 'Retrospective protocol-divergence triage')
    ax_b = fig.add_axes([0.185, 0.115, 0.285, 0.275])
    tri_ord = tri.reset_index(drop=True)
    y_tr = np.arange(len(tri_ord))[::-1]
    t_cols = [PURPLE, NEUTRAL_LT, GRAY]
    t_labels = [
        'Benchmark order\nreversed',
        'Closest 30 pairs\n(same quotas)',
        'No benchmark\nreversal',
    ]
    for idx, (y, r) in enumerate(zip(y_tr, tri_ord.itertuples())):
        rate = float(r.rate_pct)
        ax_b.barh(y, rate, height=0.52, color=t_cols[idx], edgecolor=BLK, lw=0.5, zorder=2)
        ax_b.text(rate + 0.9, y, f'{int(r.recurring_reversals)}/{int(r.total_pairs)} ({rate:.1f}%)',
                  fontsize=6.0, fontweight='bold' if idx == 0 else 'normal',
                  color=BLK, ha='left', va='center', clip_on=False)

    ax_b.set_xlim(0, 46.5)
    ax_b.set_ylim(-0.6, 2.6)
    ax_b.set_yticks(y_tr)
    ax_b.set_yticklabels(t_labels, fontsize=7.0, color=BLK, linespacing=1.12)
    ax_b.set_xticks([0, 15, 30])
    ax_b.set_xticklabels(['0%', '15%', '30%'], fontsize=7.0, color=BLK)
    ax_b.set_xlabel('Recurring opposite preferences (%)', fontsize=7.0, color=BLK, labelpad=3)
    for sp in ['top', 'right', 'bottom', 'left']:
        ax_b.spines[sp].set_visible(True)

    # --- Panel c: Classic grounded statistical chart (CLINC150 dual-rule lead + simultaneous 95% CI delta) ---
    panel_title(fig, 0.515, 0.458, 'c', 'Dual-rule lead reporting (CLINC150: MPNet − GTR)')
    rf = float(cl.R_F)
    rt = float(cl.R_T)
    dg = float(cl.relative_gain)
    lo_sim = float(cl.lo_all10)
    hi_sim = float(cl.hi_all10)
    shrink_pct = abs(dg / rf * 100.0)

    # Left sub-axis: Paired bar chart of lead under Fixed vs Tuned
    ax_c1 = fig.add_axes([0.580, 0.115, 0.188, 0.275])
    ax_c1.axhline(0, color=BLK, lw=0.65, zorder=1)
    ax_c1.bar([0, 1], [rf, rt], width=0.52, color=[BLUE, CORAL], edgecolor=BLK, lw=0.55, zorder=3)
    ax_c1.text(0, rf + 0.06, f'+{rf:.2f}', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='bottom')
    ax_c1.text(1, rt + 0.06, f'+{rt:.2f}', fontsize=6.0, fontweight='bold', color=BLK, ha='center', va='bottom')

    # Clean significance bracket above bars
    by = 1.72
    ax_c1.plot([0, 0, 1, 1], [by - 0.07, by, by, by - 0.07], color=BLK, lw=0.75, zorder=4)
    ax_c1.text(0.5, by + 0.05, f'Lead narrowed\nby {shrink_pct:.0f}%', fontsize=6.0, fontweight='bold',
               color=BLK, ha='center', va='bottom', linespacing=1.12)

    ax_c1.set_xlim(-0.55, 1.55)
    ax_c1.set_ylim(0, 2.40)
    ax_c1.set_xticks([0, 1])
    ax_c1.set_xticklabels(['Fixed\n(C = 1)', 'Validation-\ntuned'], fontsize=7.0, color=BLK)
    ax_c1.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax_c1.set_yticklabels(['0', '0.5', '1.0', '1.5', '2.0'], fontsize=7.0, color=BLK)
    ax_c1.set_ylabel('MPNet − GTR lead (pp)', fontsize=7.0, color=BLK, labelpad=2.5)
    ax_c1.spines['top'].set_visible(False)
    ax_c1.spines['right'].set_visible(False)

    # Right sub-axis: Simultaneous 95% CI forest plot of lead change δ
    ax_c2 = fig.add_axes([0.836, 0.115, 0.138, 0.275])
    ax_c2.axhline(0, color=BLK, lw=0.75, ls='--', zorder=1)
    ax_c2.plot([0, 0], [lo_sim, hi_sim], color=TEAL, lw=1.35, zorder=3)
    ax_c2.plot([-0.14, 0.14], [lo_sim, lo_sim], color=TEAL, lw=1.0, zorder=3)
    ax_c2.plot([-0.14, 0.14], [hi_sim, hi_sim], color=TEAL, lw=1.0, zorder=3)
    ax_c2.scatter([0], [dg], s=36, color=TEAL, edgecolor=BLK, lw=0.5, zorder=5)
    ax_c2.text(0.22, dg, f'{dg:+.2f} pp'.replace('-', '−'),
               fontsize=6.0, fontweight='bold', color=BLK, ha='left', va='center')

    ax_c2.set_xlim(-0.55, 0.95)
    ax_c2.set_ylim(-2.35, 0.45)
    ax_c2.set_xticks([0])
    ax_c2.set_xticklabels(['Lead change\n(δ, 95% sim. CI)'], fontsize=7.0, color=BLK)
    ax_c2.set_yticks([-2.0, -1.5, -1.0, -0.5, 0.0])
    ax_c2.set_yticklabels(['−2.0', '−1.5', '−1.0', '−0.5', '0'], fontsize=7.0, color=BLK)
    ax_c2.set_ylabel('Δ lead (Tuned − Fixed, pp)', fontsize=7.0, color=BLK, labelpad=2.0)
    ax_c2.spines['top'].set_visible(False)
    ax_c2.spines['right'].set_visible(False)

    save_both(fig, 'Fig6_NMI_Polished')


if __name__ == '__main__':
    build_fig4()
    build_fig5()
    build_fig6()
