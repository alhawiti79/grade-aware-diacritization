"""Gather every number the manuscript cites into one file, so the text never hand-copies a figure."""
import json, glob, os

g = {r['grade']: r for r in json.load(open('./out/gradient.json'))}
t = json.load(open('./out/tool_scores.json'))['results']
p = json.load(open('./out/pruner_scores.json'))
llm = {}
for f in sorted(glob.glob('./out/llm_*_scores.json')):
    name = os.path.basename(f)[4:-12]
    sc = json.load(open(f))
    bs_path = f.replace('_scores.json', '_bootstrap.json')
    bs = json.load(open(bs_path)) if os.path.exists(bs_path) else {}
    llm[name] = dict(scores=sc, boot=bs)

lp = json.load(open('./out/learned_pruner_scores.json'))
fsp = './out/llm_gemini-3.5-flash-lite_fewshot.json'
fs = json.load(open(fsp)) if os.path.exists(fsp) else None
N = dict(learned=lp, fewshot=fs,
    grades=['4', '5', '6', '7'],
    profile=g,
    total_lines=sum(g[x]['lines'] for x in g),
    total_letters=sum(g[x]['letters'] for x in g),
    tools=t, pruner=p, llm=llm,
    audit=dict(sample=50, match_before=33, g6_match_before=19, g7_match_before=14,
               kept_after=44, exact_after=35, mark_letter_errors_after=3),
    test_lines=300, llm_lines=100,
)
json.dump(N, open('./out/numbers.json', 'w'), indent=1, ensure_ascii=False)
print('lines', N['total_lines'], 'letters', N['total_letters'], 'llm models', list(llm))
