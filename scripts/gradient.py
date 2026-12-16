"""Describe how each book is diacritized: overall density and which marks are kept."""
import json, sys
sys.path.insert(0, './scripts')
from diac_utils import mark_profile

BOOKS = [(g, n, f'./books/g{g}_part1_lines.json')
         for g, n in [('4', 'Primary G4'), ('5', 'Primary G5'), ('6', 'Primary G6'), ('7', 'Intermediate G7')]]

rows = []
for g, name, path in BOOKS:
    lines = json.load(open(path, encoding='utf-8'))
    tot = {}
    full = none = 0
    for r in lines:
        p = mark_profile(r['text'])
        for k, v in p.items():
            tot[k] = tot.get(k, 0) + v
        ratio = p['marked'] / p['letters'] if p['letters'] else 0
        full += ratio >= 0.9
        none += p['marked'] == 0
    rows.append(dict(
        grade=g, book=name, lines=len(lines), letters=tot['letters'],
        marked_letters=tot['marked'] / tot['letters'],
        word_final_marked=tot['final_marked'] / tot['final'],
        word_internal_marked=tot['internal_marked'] / tot['internal'],
        shadda_per_1k=1000 * tot['shadda'] / tot['letters'],
        sukun_per_1k=1000 * tot['sukun'] / tot['letters'],
        tanween_per_1k=1000 * tot['tanween'] / tot['letters'],
        fully_marked_lines=full / len(lines), unmarked_lines=none / len(lines)))

json.dump(rows, open('./out/gradient.json', 'w'), ensure_ascii=False, indent=1)
for r in rows:
    print(r['book'])
    for k, v in r.items():
        if k not in ('grade', 'book'):
            print(f'  {k:22s} {v:.3f}' if isinstance(v, float) else f'  {k:22s} {v}')
