"""Grade-adaptive pruning: learn which of a full diacritizer's marks a grade's textbook keeps.

For every mark the base diacritizer (CATT) emits on the training lines, record whether
the textbook carries the same mark on that letter. Estimate
    P(kept | mark, position in word, letter)
with backoff to P(kept | mark, position), and keep a mark at test time when P >= t,
where t is chosen on a held-out dev split of the training lines to maximise PDS.
Training lines never include the 300 test lines used everywhere else.
"""
import json, random, sys, warnings
from collections import defaultdict
warnings.filterwarnings('ignore')
CATT = './ext/catt'
sys.path.insert(0, './scripts'); sys.path.insert(0, CATT)
from diac_utils import strip, units, pds, summarize, MARKS
import torch
from eo_pl import TashkeelModel
from tashkeel_tokenizer import TashkeelTokenizer
from utils import remove_non_arabic

torch.set_num_threads(2)
tok = TashkeelTokenizer()
model = TashkeelModel(tok, max_seq_len=1024, n_layers=6, learnable_pos_emb=False)
model.load_state_dict(torch.load(f'{CATT}/models/best_eo_mlm_ns_epoch_193.pt', map_location='cpu'))
model.eval()


def position(i, us):
    final = us[i][2]
    initial = i == 0 or us[i - 1][2]
    return 'final' if final else ('initial' if initial else 'internal')


def rebuild(hyp_units, keep):
    return ''.join(c + ''.join(sorted(ms)) + (' ' if f else '') for (c, ms, f), ms_k in zip(hyp_units, keep)
                   for ms in [ms_k])


random.seed(13)          # same test sampling as run_tools.py
N = 300
report = {}
for g in ['6', '7', '4', '5']:
    lines = [r['text'] for r in json.load(open(f'./books/g{g}_part1_lines.json', encoding='utf-8'))]
    lines = [l for l in lines if any(m in l for m in MARKS)]
    test = random.sample(lines, N)
    tset = set(test)
    train = [l for l in lines if l not in tset]
    rnd = random.Random(int(g))
    rnd.shuffle(train)
    dev, fit = train[:len(train) // 5], train[len(train) // 5:]   # dev picks the keep threshold
    hyps = model.do_tashkeel_batch([remove_non_arabic(strip(l)) for l in fit], 32, False)
    dev_hyps = model.do_tashkeel_batch([remove_non_arabic(strip(l)) for l in dev], 32, False)
    fine, back = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for ref, hyp in zip(fit, hyps):
        ru, hu = units(ref), units(hyp)
        if [c for c, _, _ in ru] != [c for c, _, _ in hu]:
            continue
        for i, ((c, rm, _), (_, hm, _)) in enumerate(zip(ru, hu)):
            pos = position(i, hu)
            for m in hm:
                k = m in rm
                fine[(m, pos, c)][0] += k; fine[(m, pos, c)][1] += 1
                back[(m, pos)][0] += k; back[(m, pos)][1] += 1

    def p_keep(m, pos, c):
        a, n = fine.get((m, pos, c), (0, 0))
        if n >= 20:
            return a / n
        a, n = back.get((m, pos), (0, 0))
        return a / n if n else 0.0

    def prune(hyp, th):
        hu = units(hyp)
        kept = [frozenset(m for m in ms if p_keep(m, position(i, hu), c) >= th) for i, (c, ms, _) in enumerate(hu)]
        return ''.join(c + ''.join(sorted(k)) + (' ' if f else '') for (c, _, f), k in zip(hu, kept))

    def score(refs, hs, th):
        tot = dict(tp=0, fp=0, fn=0, both=0, same=0)
        for ref, hyp in zip(refs, hs):
            c = pds(ref, prune(hyp, th))
            if c is None:
                continue
            for k in tot:
                tot[k] += c[k]
        return summarize(tot)['pds']

    grid = [x / 20 for x in range(1, 11)]
    th = max(grid, key=lambda t: score(dev, dev_hyps, t))
    test_hyps = model.do_tashkeel_batch([remove_non_arabic(strip(l)) for l in test], 32, False)
    tot_full = dict(tp=0, fp=0, fn=0, both=0, same=0)
    tot_pruned = dict(tp=0, fp=0, fn=0, both=0, same=0)
    pairs = []
    for ref, hyp in zip(test, test_hyps):
        hu = units(hyp)
        pruned = prune(hyp, th)
        a, b = pds(ref, hyp), pds(ref, pruned)
        if a is None or b is None:
            continue
        pairs.append((a, b))
        for k in tot_full:
            tot_full[k] += a[k]; tot_pruned[k] += b[k]
    br = random.Random(7); diffs = []
    for _ in range(2000):
        smp = [br.choice(pairs) for _ in pairs]
        sa = dict(tp=0, fp=0, fn=0, both=0, same=0); sb = dict(sa)
        for a, b in smp:
            for k in sa:
                sa[k] += a[k]; sb[k] += b[k]
        diffs.append(summarize(sb)['pds'] - summarize(sa)['pds'])
    diffs.sort()
    ci_gain = (diffs[50], diffs[1949])
    report[f'G{g}'] = dict(train_lines=len(fit), dev_lines=len(dev), threshold=th, ci_pds_gain=ci_gain, test_lines=len(pairs), catt=summarize(tot_full), catt_pruned=summarize(tot_pruned),
                           keep_rates={f'{m!r}/{pos}': round(back[(m, pos)][0] / back[(m, pos)][1], 3)
                                       for (m, pos) in sorted(back) if back[(m, pos)][1] >= 50})
    print(g, 'full', {k: round(v, 3) for k, v in report[f'G{g}']['catt'].items()})
    print(g, 'gain CI', [round(x,3) for x in ci_gain], 'threshold', th, 'pruned', {k: round(v, 3) for k, v in report[f'G{g}']['catt_pruned'].items()}, flush=True)
json.dump(report, open('./out/pruner_scores.json', 'w'), ensure_ascii=False, indent=1)
