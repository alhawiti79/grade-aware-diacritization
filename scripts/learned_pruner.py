"""Learned grade-adaptive pruning: a gradient-boosted classifier predicts, for every mark CATT emits,
whether the grade's textbook keeps it, using the letter's context (not only mark/position/letter).
Same train/dev/test splits as grade_pruner.py. CATT outputs are cached in out/catt_cache_g<g>.json.
Compares: CATT full, table pruner (grade_pruner.py), learned pruner; paired bootstrap of learned - table."""
import json, os, random, sys, warnings
from collections import defaultdict
warnings.filterwarnings('ignore')
CATT = './ext/catt'
sys.path.insert(0, './scripts'); sys.path.insert(0, CATT)
from diac_utils import strip, units, pds, summarize, MARKS
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

OUT = './out'
_model = None


def catt(lines):
    global _model
    if _model is None:
        import torch
        from eo_pl import TashkeelModel
        from tashkeel_tokenizer import TashkeelTokenizer
        torch.set_num_threads(2)
        tok = TashkeelTokenizer()
        _model = TashkeelModel(tok, max_seq_len=1024, n_layers=6, learnable_pos_emb=False)
        _model.load_state_dict(torch.load(f'{CATT}/models/best_eo_mlm_ns_epoch_193.pt', map_location='cpu'))
        _model.eval()
    from utils import remove_non_arabic
    return _model.do_tashkeel_batch([remove_non_arabic(strip(l)) for l in lines], 32, False)


def position(i, us):
    final = us[i][2]
    initial = i == 0 or us[i - 1][2]
    return 'final' if final else ('initial' if initial else 'internal')


MARK_LIST = sorted(MARKS)
LETTERS = [chr(c) for c in range(0x0621, 0x064B)]
LIDX = {c: i + 1 for i, c in enumerate(LETTERS)}


def words_of(us):
    """index of word for each unit, and word spans."""
    wid, spans, start = [], [], 0
    for i, (_, _, f) in enumerate(us):
        wid.append(len(spans))
        if f or i == len(us) - 1:
            spans.append((start, i)); start = i + 1
    return wid, spans


def features(us):
    """one feature row per (unit index, mark) for every mark on the unit."""
    wid, spans = words_of(us)
    rows, keys = [], []
    for i, (c, ms, _) in enumerate(us):
        s, e = spans[wid[i]]
        wlen = e - s + 1
        word = ''.join(u[0] for u in us[s:e + 1])
        pos = position(i, us)
        prev_c = us[i - 1][0] if i > s else ''
        next_c = us[i + 1][0] if i < e else ''
        for m in sorted(ms):
            rows.append([
                MARK_LIST.index(m), ['initial', 'internal', 'final'].index(pos), LIDX.get(c, 0),
                LIDX.get(prev_c, 0), LIDX.get(next_c, 0), wlen, i - s, e - i,
                int(word.startswith('ال')), int(word.startswith('وال') or word.startswith('بال') or word.startswith('فال')),
                len(ms), int('ّ' in ms), wid[i], len(spans), int(c in 'اويى'), int(next_c in 'اوي'),
            ])
            keys.append((i, m))
    return rows, keys


CAT = [0, 1, 2, 3, 4]


def dataset(refs, hyps):
    X, y = [], []
    for ref, hyp in zip(refs, hyps):
        ru, hu = units(ref), units(hyp)
        if [c for c, _, _ in ru] != [c for c, _, _ in hu]:
            continue
        rows, keys = features(hu)
        X += rows
        y += [int(m in ru[i][1]) for i, m in keys]
    return np.array(X), np.array(y)


def prune(hyp, clf, th):
    hu = units(hyp)
    rows, keys = features(hu)
    keep = defaultdict(set)
    if rows:
        p = clf.predict_proba(np.array(rows))[:, 1]
        for (i, m), pi in zip(keys, p):
            if pi >= th:
                keep[i].add(m)
    return ''.join(c + ''.join(sorted(keep[i])) + (' ' if f else '') for i, (c, _, f) in enumerate(hu))


def agg(refs, hyps):
    tot = dict(tp=0, fp=0, fn=0, both=0, same=0)
    for r, h in zip(refs, hyps):
        c = pds(r, h)
        if c is None:
            continue
        for k in tot:
            tot[k] += c[k]
    return summarize(tot)


table = json.load(open(f'{OUT}/pruner_scores.json'))
random.seed(13)
N = 300
report, EXAMPLES = {}, {}
for g in ['6', '7', '4', '5']:
    lines = [r['text'] for r in json.load(open(f'./books/g{g}_part1_lines.json', encoding='utf-8'))]
    lines = [l for l in lines if any(m in l for m in MARKS)]
    test = random.sample(lines, N)
    tset = set(test)
    train = [l for l in lines if l not in tset]
    rnd = random.Random(int(g)); rnd.shuffle(train)
    dev, fit = train[:len(train) // 5], train[len(train) // 5:]
    cp = f'{OUT}/catt_cache_g{g}.json'
    if os.path.exists(cp):
        C = json.load(open(cp, encoding='utf-8'))
    else:
        C = dict(fit=catt(fit), dev=catt(dev), test=catt(test))
        json.dump(C, open(cp, 'w', encoding='utf-8'), ensure_ascii=False)
    X, y = dataset(fit, C['fit'])
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                                         categorical_features=CAT, early_stopping=False, random_state=0).fit(X, y)
    grid = [x / 20 for x in range(1, 19)]
    th = max(grid, key=lambda t: agg(dev, [prune(h, clf, t) for h in C['dev']])['pds'])
    learned = [prune(h, clf, th) for h in C['test']]
    # paired per-line stats: full CATT vs learned, aligned lines only
    pairs = []
    for r, h, l in zip(test, C['test'], learned):
        a, b = pds(r, h), pds(r, l)
        if a is None or b is None:
            continue
        pairs.append((a, b))
    br = random.Random(7); diffs = []
    for _ in range(2000):
        smp = [br.choice(pairs) for _ in pairs]
        sa = dict(tp=0, fp=0, fn=0, both=0, same=0); sb = dict(sa)
        for a, b in smp:
            for k in sa:
                sa[k] += a[k]; sb[k] += b[k]
        diffs.append(summarize(sb)['pds'] - summarize(sa)['pds'])
    diffs.sort()
    res = agg(test, learned)
    EXAMPLES[g] = [dict(ref=r, catt=h, learned=l) for r, h, l in zip(test, C['test'], learned)]
    report[f'G{g}'] = dict(threshold=th, train_marks=int(len(y)), kept_share=float(y.mean()),
                           catt=agg(test, C['test']), learned=res,
                           table=table[f'G{g}']['catt_pruned'],
                           ci_gain_vs_full=(diffs[50], diffs[1949]))
    print(g, 'th', th, 'full', round(report[f'G{g}']['catt']['pds'], 3), 'table', round(report[f'G{g}']['table']['pds'], 3),
          'learned', round(res['pds'], 3), 'P', round(res['precision'], 3), 'R', round(res['recall'], 3),
          'CI', [round(x, 3) for x in report[f'G{g}']['ci_gain_vs_full']], flush=True)
json.dump(EXAMPLES, open(f'{OUT}/learned_pruner_outputs.json', 'w'), ensure_ascii=False, indent=1)
json.dump(report, open(f'{OUT}/learned_pruner_scores.json', 'w'), ensure_ascii=False, indent=1)
