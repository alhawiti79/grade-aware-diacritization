"""Few-shot grade-conditioned prompt: the model sees K textbook lines of the target grade
(bare -> as printed) before the test line. Same 100 test lines as llm_grade_conditioned.py.
Writes out/llm_<model>_fewshot.json with scores and a paired bootstrap against the full prompt."""
import json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location('lgc', './scripts/llm_grade_conditioned.py')
lgc = importlib.util.module_from_spec(spec); spec.loader.exec_module(lgc)
from diac_utils import strip, pds, summarize, MARKS

MODEL = sys.argv[1] if len(sys.argv) > 1 else 'gemini-3.5-flash-lite'
N, K = 100, 8
OUT = './out'
cpath = f'{OUT}/llm_{MODEL}_fewshot_cache.jsonl'
CACHE = {}
if os.path.exists(cpath):
    for ln in open(cpath, encoding='utf-8'):
        d = json.loads(ln); CACHE[d['p']] = d['h']

TMPL = ('أنت مؤلف كتب مدرسية في المملكة العربية السعودية. هذه أسطر من كتاب لغتي لطلاب {grade}، '
        'كل سطر غير مشكول يليه كما شُكِّل في الكتاب. لاحظ أن الكتاب لا يشكّل كل الحروف، بل يضع ما يحتاجه طالب هذا الصف فقط.\n\n'
        '{examples}\n\nشكّل النص الآتي بالطريقة نفسها التي يُشكَّل بها في هذا الكتاب. لا تغيّر أي حرف ولا تضف كلمات ولا تحذفها، '
        'وأعد النص المشكول فقط دون أي شرح.\n\nالنص:\n{text}')

full_out = json.load(open(f'{OUT}/llm_{MODEL}_outputs.json', encoding='utf-8'))
full_map = {(r['grade'], r['ref']): r['hyp'] for r in full_out if r['cond'] == 'full'}

random.seed(13)
report, raw = {}, []
for g, gname in lgc.GRADE_NAMES.items():
    lines = [r['text'] for r in json.load(open(f'./books/g{g}_part1_lines.json', encoding='utf-8'))]
    lines = [l for l in lines if any(m in l for m in MARKS)]
    sample = random.sample(lines, N)               # identical to llm_grade_conditioned.py
    pool = [l for l in lines if l not in set(sample) and 25 <= len(strip(l)) <= 90]
    ex = random.Random(100 + int(g)).sample(pool, K)
    examples = '\n\n'.join(f'غير مشكول: {strip(e)}\nفي الكتاب: {e}' for e in ex)
    tot = {k: dict(tp=0, fp=0, fn=0, both=0, same=0) for k in ('full', 'fewshot')}
    pairs, changed = [], 0
    for ref in sample:
        prompt = TMPL.format(grade=gname, examples=examples, text=strip(ref))
        if prompt in CACHE:
            hyp = CACHE[prompt]
        else:
            hyp = lgc.call('gemini', MODEL, prompt)
            if hyp:
                CACHE[prompt] = hyp
                with open(cpath, 'a', encoding='utf-8') as fh:
                    fh.write(json.dumps({'p': prompt, 'h': hyp}, ensure_ascii=False) + '\n')
            time.sleep(0.3)
        raw.append(dict(grade=g, ref=ref, hyp=hyp))
        b = pds(ref, hyp)
        if b is None:
            changed += 1; continue
        for k in tot['fewshot']:
            tot['fewshot'][k] += b[k]
        a = pds(ref, full_map.get((g, ref), ''))
        if a is not None:
            pairs.append((a, b))
    fs = dict(tp=0, fp=0, fn=0, both=0, same=0); fl = dict(fs)
    for a, b in pairs:
        for k in fs:
            fl[k] += a[k]; fs[k] += b[k]
    br = random.Random(7); diffs = []
    for _ in range(2000):
        smp = [br.choice(pairs) for _ in pairs]
        sa = dict(tp=0, fp=0, fn=0, both=0, same=0); sb = dict(sa)
        for a, b in smp:
            for k in sa:
                sa[k] += a[k]; sb[k] += b[k]
        diffs.append(summarize(sb)['pds'] - summarize(sa)['pds'])
    diffs.sort()
    report[f'G{g}'] = dict(fewshot=dict(summarize(tot['fewshot']), letters_changed_lines=changed),
                           paired_n=len(pairs), paired_full=summarize(fl), paired_fewshot=summarize(fs),
                           diff=summarize(fs)['pds'] - summarize(fl)['pds'], ci_diff=(diffs[50], diffs[1949]), k=K)
    print(g, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in report[f'G{g}']['fewshot'].items()}),
          'diff', round(report[f'G{g}']['diff'], 3), [round(x, 3) for x in report[f'G{g}']['ci_diff']], flush=True)
json.dump(report, open(f'{OUT}/llm_{MODEL}_fewshot.json', 'w'), ensure_ascii=False, indent=1)
json.dump(raw, open(f'{OUT}/llm_{MODEL}_fewshot_outputs.json', 'w'), ensure_ascii=False, indent=1)
