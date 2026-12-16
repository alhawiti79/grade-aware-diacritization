"""Score CATT (encoder-only checkpoint) on the same textbook samples as run_tools.py."""
import json, random, sys, os, warnings
warnings.filterwarnings('ignore')
CATT = './ext/catt'
sys.path.insert(0, './scripts')
sys.path.insert(0, CATT)
from diac_utils import strip, pds, summarize, MARKS, units
import torch
from eo_pl import TashkeelModel
from tashkeel_tokenizer import TashkeelTokenizer
from utils import remove_non_arabic

torch.set_num_threads(2)
tok = TashkeelTokenizer()
model = TashkeelModel(tok, max_seq_len=1024, n_layers=6, learnable_pos_emb=False)
model.load_state_dict(torch.load(f'{CATT}/models/best_eo_mlm_ns_epoch_193.pt', map_location='cpu'))
model.eval()

random.seed(13)          # same sampling as run_tools.py
N = 300
res = {}
for g in ['6', '7', '4', '5']:
    lines = [r['text'] for r in json.load(open(f'./books/g{g}_part1_lines.json', encoding='utf-8'))]
    lines = [l for l in lines if any(m in l for m in MARKS)]
    sample = random.sample(lines, N)
    inputs = [remove_non_arabic(strip(r)) for r in sample]
    outs = model.do_tashkeel_batch(inputs, 32, False)
    tot = dict(tp=0, fp=0, fn=0, both=0, same=0)
    aligned = 0
    for ref, hyp in zip(sample, outs):
        c = pds(ref, hyp)
        if c is None:
            continue
        aligned += 1
        for k in tot:
            tot[k] += c[k]
    res[f'G{g}'] = dict(summarize(tot), aligned_lines=aligned)
    print(g, res[f'G{g}'], flush=True)
d = json.load(open('./out/tool_scores.json'))
for g in res:
    d['results'][g]['catt'] = res[g]
json.dump(d, open('./out/tool_scores.json', 'w'), ensure_ascii=False, indent=1)
