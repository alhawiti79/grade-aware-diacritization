"""Shared helpers: split text into (letter, marks) units, classify marks, and the PDS metric."""
import re

LETTER = re.compile(r'[ء-ي]')
MARKS = set(chr(c) for c in range(0x064B, 0x0653))
SHADDA, SUKUN = 'ّ', 'ْ'
TANWEEN = {'ً', 'ٌ', 'ٍ'}


def units(text):
    """Return a list of (letter, frozenset(marks), is_word_final) for every Arabic letter."""
    out = []
    chars = list(text)
    i, n = 0, len(chars)
    while i < n:
        c = chars[i]
        if LETTER.match(c):
            j, m = i + 1, set()
            while j < n and chars[j] in MARKS:
                m.add(chars[j])
                j += 1
            # word-final if the next non-mark char is not an Arabic letter
            final = not (j < n and LETTER.match(chars[j]))
            out.append((c, frozenset(m), final))
            i = j
        else:
            i += 1
    return out


def strip(text):
    return ''.join(c for c in text if c not in MARKS)


def mark_profile(text):
    """Counts used to describe how a text is diacritized."""
    u = units(text)
    p = dict(letters=len(u), marked=0, final=0, final_marked=0, internal=0, internal_marked=0,
             shadda=0, sukun=0, tanween=0)
    for _, m, final in u:
        has = bool(m)
        p['marked'] += has
        if final:
            p['final'] += 1
            p['final_marked'] += has
        else:
            p['internal'] += 1
            p['internal_marked'] += has
        p['shadda'] += SHADDA in m
        p['sukun'] += SUKUN in m
        p['tanween'] += bool(m & TANWEEN)
    return p


def pds(ref, hyp):
    """Pedagogical Diacritization Score of hyp against ref (same base letters).

    Decision: does a letter carry any mark? Precision/recall/F1 against the reference.
    Mark accuracy: among letters marked in both, are the mark sets identical?
    PDS = Decision-F1 x Mark accuracy. Returns None when the base letters differ.
    """
    ru, hu = units(ref), units(hyp)
    if [c for c, _, _ in ru] != [c for c, _, _ in hu]:
        return None
    tp = fp = fn = both = same = 0
    for (_, rm, _), (_, hm, _) in zip(ru, hu):
        r, h = bool(rm), bool(hm)
        tp += r and h
        fp += h and not r
        fn += r and not h
        if r and h:
            both += 1
            same += rm == hm
    return dict(tp=tp, fp=fp, fn=fn, both=both, same=same)


def summarize(counts):
    tp, fp, fn = counts['tp'], counts['fp'], counts['fn']
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = counts['same'] / counts['both'] if counts['both'] else 0.0
    return dict(precision=prec, recall=rec, decision_f1=f1, mark_accuracy=acc, pds=f1 * acc)
