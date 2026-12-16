"""Score diacritization systems against the textbook's own (pedagogical) diacritization.

Systems
  none        : output with no marks
  mishkal     : Mishkal full diacritization (open-source, rule/statistics based)
  mishkal+G   : Mishkal output filtered to the mark types the grade keeps
                (G7 keeps mostly word-final marks, shadda and tanween)

Also reports the classic full-diacritization view: how much of the textbook's marks
Mishkal reproduces (mark accuracy on letters marked in both).
"""
import json, random, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, './scripts')
from diac_utils import units, strip, pds, summarize, MARKS, SHADDA, TANWEEN
import mishkal.tashkeel as tk

random.seed(13)
N = 300
TOOL = tk.TashkeelClass()


def filter_g7(text):
    """Keep only word-final marks, shadda and tanween (the G7 textbook profile)."""
    out, chars, i = [], list(text), 0
    while i < len(chars):
        c = chars[i]
        out.append(c)
        if 'ء' <= c <= 'ي':
            j, ms = i + 1, []
            while j < len(chars) and chars[j] in MARKS:
                ms.append(chars[j]); j += 1
            final = not (j < len(chars) and 'ء' <= chars[j] <= 'ي')
            keep = [m for m in ms if final or m == SHADDA or m in TANWEEN]
            out.extend(keep)
            i = j
        else:
            i += 1
    return ''.join(out)


def align(ref, hyp):
    """Mishkal can alter base letters (e.g. hamza, alef maqsura). Keep only lines that match."""
    return [c for c, _, _ in units(ref)] == [c for c, _, _ in units(hyp)]


results, examples = {}, {}
for g in ['6', '7', '4', '5']:
    lines = [r['text'] for r in json.load(open(f'./books/g{g}_part1_lines.json', encoding='utf-8'))]
    lines = [l for l in lines if any(m in l for m in MARKS)]      # textbook marked at least something
    sample = random.sample(lines, N)
    sys_out = {'none': [], 'mishkal': [], 'mishkal+G7filter': []}
    kept = 0
    for ref in sample:
        hyp = TOOL.tashkeel(strip(ref)).strip()
        if not align(ref, hyp):
            continue
        kept += 1
        sys_out['none'].append((ref, strip(ref)))
        sys_out['mishkal'].append((ref, hyp))
        sys_out['mishkal+G7filter'].append((ref, filter_g7(hyp)))
    res = {}
    for name, pairs in sys_out.items():
        tot = dict(tp=0, fp=0, fn=0, both=0, same=0)
        for ref, hyp in pairs:
            c = pds(ref, hyp)
            for k in tot: tot[k] += c[k]
        res[name] = summarize(tot)
    res['_aligned_lines'] = kept
    results[f'G{g}'] = res
    examples[f'G{g}'] = [dict(textbook=r, mishkal=h) for r, h in sys_out['mishkal'][:5]]

json.dump(dict(results=results, examples=examples), open('./out/tool_scores.json', 'w'),
          ensure_ascii=False, indent=1)
for g, res in results.items():
    print(g, 'aligned lines:', res.pop('_aligned_lines'))
    for name, s in res.items():
        print(f"  {name:18s} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['decision_f1']:.3f} "
              f"MarkAcc={s['mark_accuracy']:.3f} PDS={s['pds']:.3f}")
