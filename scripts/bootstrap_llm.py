"""Paired bootstrap for the grade-conditioned vs full prompt, per grade.

Resamples lines (with replacement) and recomputes PDS for both conditions on the
same lines, giving a 95% interval for each PDS and for the difference.
"""
import json, random, sys
sys.path.insert(0, './scripts')
from diac_utils import pds, summarize

path = sys.argv[1]
rows = json.load(open(path, encoding='utf-8'))
random.seed(7)
B = 2000
out = {}
for g in sorted({r['grade'] for r in rows}):
    by_ref = {}
    for r in rows:
        if r['grade'] == g:
            by_ref.setdefault(r['ref'], {})[r['cond']] = r['hyp']
    # keep lines scored in both conditions so the comparison is paired
    pairs = []
    for ref, d in by_ref.items():
        if 'full' in d and 'grade' in d:
            cf, cg = pds(ref, d['full']), pds(ref, d['grade'])
            if cf is not None and cg is not None:
                pairs.append((cf, cg))

    def score(sample, i):
        tot = dict(tp=0, fp=0, fn=0, both=0, same=0)
        for p in sample:
            for k in tot:
                tot[k] += p[i][k]
        return summarize(tot)['pds']

    full, grade = score(pairs, 0), score(pairs, 1)
    diffs, fs, gs = [], [], []
    for _ in range(B):
        s = [random.choice(pairs) for _ in pairs]
        a, b = score(s, 0), score(s, 1)
        fs.append(a); gs.append(b); diffs.append(b - a)
    ci = lambda v: (sorted(v)[int(0.025 * B)], sorted(v)[int(0.975 * B) - 1])
    out[f'G{g}'] = dict(paired_lines=len(pairs), pds_full=full, pds_grade=grade, diff=grade - full,
                        ci_full=ci(fs), ci_grade=ci(gs), ci_diff=ci(diffs))
print(json.dumps(out, indent=1))
json.dump(out, open(path.replace('_outputs.json', '_bootstrap.json'), 'w'), indent=1)
