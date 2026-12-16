# Grade-Aware Arabic Diacritization

Code and results for the paper *Grade-Aware Arabic Diacritization: A Textbook Benchmark, Metric, and Pruning Method*.

The paper measures how official Saudi Arabic-language textbooks (Lughati, Grades 4–7) diacritize text, defines the
Pedagogical Diacritization Score (PDS), evaluates full diacritizers and an LLM against the textbooks, and proposes
grade-adaptive pruning (a frequency-table and a learned variant).

## Contents

| Folder | What it holds |
|---|---|
| `scripts/` | extraction and glyph repair, PDS metric, experiments, figures |
| `results/numbers.json` | every score reported in the paper |

The textbook text itself is not redistributed. The books are free to download from the Ministry of Education's
iEN platform, and `extract_clean.py` rebuilds the lines from them (expected counts: Grade 4 1,508 lines,
Grade 5 1,550, Grade 6 1,682, Grade 7 2,942).

## Reproducing

Run every command from the repository root.

```bash
pip install pymupdf mishkal torch pytorch_lightning kaldialign scikit-learn matplotlib numpy
git clone https://github.com/abjadai/catt ext/catt     # then download best_eo_mlm_ns_epoch_193.pt
                                                       # from the CATT releases into ext/catt/models/
mkdir -p books out/figs

# 1. Rebuild the resource (one PDF per grade, first term, edition 1448 AH)
for g in 4 5 6 7; do
  python scripts/extract_clean.py path/to/lughati_g${g}_sm1_part1.pdf books/g${g}_part1_lines.json
done

# 2. Profile and full diacritizers
python scripts/gradient.py
python scripts/run_tools.py          # Mishkal
python scripts/run_catt.py           # CATT

# 3. Grade-adaptive pruning
python scripts/grade_pruner.py       # frequency-table variant
PYTHONHASHSEED=0 python scripts/learned_pruner.py   # learned variant

# 4. LLM (needs a Gemini API key in ./secrets/gemini_key)
python scripts/llm_grade_conditioned.py --provider gemini --model gemini-3.5-flash-lite --n 100
python scripts/bootstrap_llm.py out/llm_gemini-3.5-flash-lite_outputs.json
python scripts/llm_fewshot.py gemini-3.5-flash-lite

# 5. Numbers and figures
python scripts/collect.py && python scripts/figures.py   # figures go to out/figs
```

Random seeds are fixed (test sampling seed 13, 300 test lines per grade, 100 for the LLM).

## The PDS metric

`scripts/diac_utils.py`: `pds(reference, hypothesis)` returns per-line counts. PDS = decision F1 (is a letter
marked or bare) × mark accuracy (identical mark set on letters both mark). Lines whose base letters differ are not scored.

## Licence

Code: MIT. Textbooks: © Saudi Ministry of Education, not included.
