"""Grade-conditioned diacritization with an LLM, scored with PDS against the textbook.

Two prompts per line:
  full  : "diacritize this text fully"            (what current benchmarks ask for)
  grade : "diacritize as a grade-N Saudi textbook" (pedagogical, the new condition)

Usage:
  export ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY with --provider openai
  python3 llm_grade_conditioned.py --provider anthropic --model claude-sonnet-4-5 --n 150

Needs network access to the provider's API host (add it to the allowed domains).
"""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diac_utils import strip, pds, summarize, MARKS

GRADE_NAMES = {'6': 'الصف السادس الابتدائي', '7': 'الصف الأول المتوسط'}

PROMPT_FULL = ('شكّل النص العربي الآتي تشكيلًا كاملًا. لا تغيّر أي حرف ولا تضف كلمات ولا تحذفها، '
               'وأعد النص المشكول فقط دون أي شرح.\n\nالنص:\n{text}')
PROMPT_GRADE = ('أنت مؤلف كتب مدرسية في المملكة العربية السعودية. شكّل النص الآتي بالقدر الذي يُشكَّل به '
                'في كتاب لغتي لطلاب {grade}، أي ضع الحركات التي يحتاجها طالب هذا الصف فقط واترك ما سواها. '
                'لا تغيّر أي حرف ولا تضف كلمات ولا تحذفها، وأعد النص فقط دون أي شرح.\n\nالنص:\n{text}')


def clean_reply(t):
    t = t.replace('**', '').replace('`', '').strip()
    lines = [l.strip() for l in t.split('\n') if l.strip()]
    # keep the line with the most Arabic letters (drops any preamble the model adds)
    return max(lines, key=lambda l: sum('\u0621' <= c <= '\u064A' for c in l)) if lines else ''


def call(provider, model, prompt):
    if provider == 'gemini':
        import urllib.request, urllib.error
        key = open(os.environ.get('GEMINI_KEY_FILE', './secrets/gemini_key')).read().strip()
        body = json.dumps({'contents': [{'parts': [{'text': prompt}]}],
                           'generationConfig': {'temperature': 0}}).encode()
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, data=body, headers={'x-goog-api-key': key,
                                                                        'Content-Type': 'application/json'})
                r = json.load(urllib.request.urlopen(req, timeout=90))
                return clean_reply(r['candidates'][0]['content']['parts'][0]['text'])
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 503):
                    time.sleep(15 * (attempt + 1)); continue
                raise
            except (TimeoutError, OSError, KeyError, IndexError):
                time.sleep(10 * (attempt + 1)); continue   # network hiccup or empty reply
        return ''                                           # counted as an unaligned (failed) line
    if provider == 'anthropic':
        import anthropic
        client = anthropic.Anthropic()
        r = client.messages.create(model=model, max_tokens=1024, temperature=0,
                                   messages=[{'role': 'user', 'content': prompt}])
        return r.content[0].text.strip()
    if provider == 'openai':
        from openai import OpenAI
        client = OpenAI()
        r = client.chat.completions.create(model=model, temperature=0,
                                           messages=[{'role': 'user', 'content': prompt}])
        return r.choices[0].message.content.strip()
    raise ValueError(provider)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--provider', default='anthropic', choices=['gemini', 'anthropic', 'openai'])
    ap.add_argument('--model', required=True)
    ap.add_argument('--n', type=int, default=150)
    ap.add_argument('--books', default='./books')
    ap.add_argument('--out', default='./out')
    a = ap.parse_args()
    random.seed(13)
    report, raw = {}, []
    tag0 = a.model.replace('/', '_')
    cpath = f'{a.out}/llm_{tag0}_cache.jsonl'
    CACHE = {}
    if os.path.exists(cpath):
        for ln in open(cpath, encoding='utf-8'):
            d = json.loads(ln); CACHE[d['p']] = d['h']
    for g, gname in GRADE_NAMES.items():
        lines = [r['text'] for r in json.load(open(f'{a.books}/g{g}_part1_lines.json', encoding='utf-8'))]
        lines = [l for l in lines if any(m in l for m in MARKS)]
        sample = random.sample(lines, min(a.n, len(lines)))
        tot = {k: dict(tp=0, fp=0, fn=0, both=0, same=0) for k in ('full', 'grade')}
        changed = {'full': 0, 'grade': 0}
        for ref in sample:
            for cond, tmpl in (('full', PROMPT_FULL), ('grade', PROMPT_GRADE)):
                prompt = tmpl.format(text=strip(ref), grade=gname)
                if prompt in CACHE:
                    hyp = CACHE[prompt]
                else:
                    hyp = call(a.provider, a.model, prompt)
                    if hyp:
                        CACHE[prompt] = hyp
                        with open(cpath, 'a', encoding='utf-8') as fh:
                            fh.write(json.dumps({'p': prompt, 'h': hyp}, ensure_ascii=False) + '\n')
                c = pds(ref, hyp)
                raw.append(dict(grade=g, cond=cond, ref=ref, hyp=hyp, aligned=c is not None))
                if c is None:                    # model changed letters: counted, not scored
                    changed[cond] += 1
                    continue
                for k in tot[cond]:
                    tot[cond][k] += c[k]
                time.sleep(0.2)
        report[f'G{g}'] = {cond: dict(summarize(tot[cond]), letters_changed_lines=changed[cond])
                           for cond in tot}
    tag = a.model.replace('/', '_')
    json.dump(report, open(f'{a.out}/llm_{tag}_scores.json', 'w'), ensure_ascii=False, indent=1)
    json.dump(raw, open(f'{a.out}/llm_{tag}_outputs.json', 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
