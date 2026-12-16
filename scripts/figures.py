"""Paper figures.

Fig 1: how each textbook grade is diacritized (lines across grades).
Fig 2: PDS of the open diacritizers and the proposed pruner across grades.
Fig 3: LLM PDS, full vs grade-conditioned prompt, with bootstrap 95% intervals.
"""
import json, os, glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

C = ['#257de0', '#f47230', '#00b894', '#f2a600']          # categorical slots 1-4, fixed order
INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': MUTED,
                     'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': MUTED})
OUT = './out/figs'
os.makedirs(OUT, exist_ok=True)
GR = ['4', '5', '6', '7']
XL = ['Grade 4', 'Grade 5', 'Grade 6', 'Grade 7']


def style(ax):
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(8, 0), textcoords='offset points', va='center', fontsize=9, color=INK)


# Fig 1
g = {r['grade']: r for r in json.load(open('./out/gradient.json'))}
series = [('Word-final letters marked', 'word_final_marked'),
          ('All letters marked', 'marked_letters'),
          ('Word-internal letters marked', 'word_internal_marked')]
fig, ax = plt.subplots(figsize=(6.6, 3.4), dpi=300)
for i, (name, key) in enumerate(series):
    ys = [g[x][key] for x in GR]
    ax.plot(range(4), ys, color=C[i], linewidth=2, marker='o', markersize=5, label=name)
    end_label(ax, 3, ys[-1], f'{ys[-1]:.0%}')
ax.axvspan(2.5, 3.5, color='#f2f2f2', zorder=0)
ax.text(3, 0.68, 'intermediate', ha='center', fontsize=8.5, color=MUTED)
ax.text(1, 0.68, 'primary', ha='center', fontsize=8.5, color=MUTED)
ax.set_xticks(range(4)); ax.set_xticklabels(XL)
ax.set_xlim(-0.3, 3.5); ax.set_ylim(0, 0.72)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_ylabel('Share of letters')
ax.legend(frameon=False, loc='lower left', fontsize=9)
style(ax)
fig.tight_layout(); fig.savefig(f'{OUT}/fig1_profile.png'); plt.close(fig)

# Fig 2
t = json.load(open('./out/tool_scores.json'))['results']
p = json.load(open('./out/pruner_scores.json'))
lines = [('Mishkal (full)', [t[f'G{x}']['mishkal']['pds'] for x in GR]),
         ('CATT (full)', [t[f'G{x}']['catt']['pds'] for x in GR]),
         ('CATT + table pruning', [p[f'G{x}']['catt_pruned']['pds'] for x in GR])]
lp = './out/learned_pruner_scores.json'
if os.path.exists(lp):
    q = json.load(open(lp))
    lines.append(('CATT + learned pruning', [q[f'G{x}']['learned']['pds'] for x in GR]))
fig, ax = plt.subplots(figsize=(6.6, 3.4), dpi=300)
for i, (name, ys) in enumerate(lines):
    ax.plot(range(4), ys, color=C[i], linewidth=2, marker='o', markersize=5, label=name)
    end_label(ax, 3, ys[-1], f'{ys[-1]:.2f}')
ax.axvspan(2.5, 3.5, color='#f2f2f2', zorder=0)
ax.set_xticks(range(4)); ax.set_xticklabels(XL)
ax.set_xlim(-0.3, 3.5); ax.set_ylim(0, 1)
ax.set_ylabel('PDS (higher = closer to textbook)')
ax.legend(frameon=False, loc='lower left', fontsize=8.5)
style(ax)
fig.tight_layout(); fig.savefig(f'{OUT}/fig2_pds.png'); plt.close(fig)

# Fig 3: change in PDS relative to the "diacritize fully" prompt (paired bootstrap 95% CI)
import numpy as np
bs = './out/llm_gemini-3.5-flash-lite_bootstrap.json'
fsj = './out/llm_gemini-3.5-flash-lite_fewshot.json'
if os.path.exists(bs):
    B = json.load(open(bs)); F = json.load(open(fsj)) if os.path.exists(fsj) else None
    conds = [('Grade instruction (zero-shot)', lambda g: (B[g]['diff'], B[g]['ci_diff']))]
    if F:
        conds.append(('Grade instruction + 8 textbook examples', lambda g: (F[g]['diff'], F[g]['ci_diff'])))
    fig, ax = plt.subplots(figsize=(6.6, 3.2), dpi=300)
    x = np.arange(2); w = 0.34
    for j, (lab, fn) in enumerate(conds):
        vals = [fn(g)[0] for g in ['G6', 'G7']]
        lo = [v - fn(g)[1][0] for v, g in zip(vals, ['G6', 'G7'])]
        hi = [fn(g)[1][1] - v for v, g in zip(vals, ['G6', 'G7'])]
        ax.bar(x + (j - (len(conds) - 1) / 2) * (w + 0.03), vals, width=w, color=C[j + 1], label=lab,
               yerr=[lo, hi], error_kw=dict(ecolor=INK, elinewidth=1, capsize=3))
    ax.axhline(0, color=INK, linewidth=1)
    ax.set_xticks(x); ax.set_xticklabels(['Grade 6 textbook', 'Grade 7 textbook'])
    ax.set_ylabel('PDS change vs. "diacritize fully"')
    ax.legend(frameon=False, loc='lower left', fontsize=8.5)
    style(ax)
    fig.tight_layout(); fig.savefig(f'{OUT}/fig3_llm.png'); plt.close(fig)

# Fig 0: pipeline
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(6.8, 2.6), dpi=300)
ax.set_xlim(0, 10); ax.set_ylim(0, 3.6); ax.axis('off')
def box(x, y, w, h, title, sub, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12', fc=col, ec=MUTED, lw=0.8))
    ax.text(x + w / 2, y + h * 0.64, title, ha='center', va='center', fontsize=8.6, color=INK, weight='bold')
    ax.text(x + w / 2, y + h * 0.28, sub, ha='center', va='center', fontsize=7.2, color=INK)
def arrow(x1, y1, x2, y2):
    ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=1))
L1, L2 = '#e8f1fc', '#fdeee4'
box(0.1, 2.15, 2.9, 1.2, 'Textbook PDFs', 'Lughati, Grades 4-7 (iEN)', L1)
box(3.55, 2.15, 2.9, 1.2, 'Glyph-level extraction', 'ligature repair, order checks', L1)
box(7.0, 2.15, 2.9, 1.2, 'Audited resource', '7,682 lines, 211,635 letters', L1)
box(0.1, 0.2, 2.9, 1.2, 'Full diacritizer', 'Mishkal, CATT, Gemini', L2)
box(3.55, 0.2, 2.9, 1.2, 'Grade-adaptive pruning', 'table or learned (per grade)', L2)
box(7.0, 0.2, 2.9, 1.2, 'PDS vs. textbook', 'placement F1 x mark accuracy', L2)
arrow(3.0, 2.75, 3.55, 2.75); arrow(6.45, 2.75, 7.0, 2.75)
arrow(3.0, 0.8, 3.55, 0.8); arrow(6.45, 0.8, 7.0, 0.8)
arrow(7.6, 2.15, 1.55, 1.4)
ax.text(4.6, 1.78, 'strip marks: bare text in', fontsize=7.2, color=MUTED, ha='center', va='center', bbox=dict(fc='white', ec='none', pad=1.5))
arrow(8.45, 2.15, 8.45, 1.4)
ax.text(8.55, 1.75, 'reference', fontsize=7.2, color=MUTED)
fig.tight_layout(); fig.savefig(f'{OUT}/fig0_pipeline.png'); plt.close(fig)
