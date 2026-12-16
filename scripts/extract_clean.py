"""Extract diacritized Arabic lines from a Saudi textbook PDF.

The textbook fonts encode the lam-alef ligature as a zero-width alef followed by a
wide lam, so plain text extraction yields "عالمات" for "علامات". This script reads
glyph boxes and rebuilds the ligature, then cleans the remaining artefacts.
"""
import sys, re, json
import pymupdf

ALEFS = set('اأإآ')
DIA = 'ً-ْ'
JUNK = re.compile(r'[A-Za-z -ÿ�ـ]')  # Latin/symbol glyph artefacts, replacement char, tatweel


MARKS = set(chr(c) for c in range(0x064B, 0x0653))


def width(ch):
    return ch['bbox'][2] - ch['bbox'][0]


def span_text(chars):
    """Rebuild lam-alef ligatures: zero-width alef(s) + marks + a lam glyph."""
    # The fonts draw lam+X ligatures (لا، لأ، لج، لح، لخ، لم ...) as a zero-width X
    # followed by a wide lam, so the extracted order is reversed. Swap them back.
    out, i, n = [], 0, len(chars)
    while i < n:
        c = chars[i]['c']
        if c not in MARKS and c != 'ل' and 'ء' <= c <= 'ي' and width(chars[i]) < 0.3:
            j, letters, marks = i, [], []
            while j < n and width(chars[j]) < 0.3 and chars[j]['c'] != 'ل' and (
                    chars[j]['c'] in MARKS or 'ء' <= chars[j]['c'] <= 'ي'):
                (marks if chars[j]['c'] in MARKS else letters).append(chars[j]['c'])
                j += 1
            if j < n and chars[j]['c'] == 'ل':
                x0 = chars[j]['bbox'][0]
                j += 1
                # marks drawn at the ligature's own position belong to it
                while j < n and chars[j]['c'] in MARKS and abs(chars[j]['bbox'][0] - x0) < 0.3:
                    marks.append(chars[j]['c'])
                    j += 1
                letter = letters[-1]
                uniq = ''.join(dict.fromkeys(marks))
                out.append('ل' + uniq + letter if letter in ALEFS else 'ل' + letter + uniq)
                i = j
                continue
        out.append(c)
        i += 1
    return ''.join(out)


def line_text(line):
    """Join the spans of a PDF line, repairing what some textbook fonts do.

    Keeps the PDF's span order, drops repeated spans (shadow text) and filler space
    glyphs that sit inside another span (lam-alef ligatures). No spaces are added at
    gaps: these fonts leave gaps inside words (for example around س and ص). Returns None when spans run in the
    wrong direction, since the reading order cannot be trusted then.
    """
    spans, seen = [], set()
    for sp in line['spans']:
        t = span_text(sp['chars'])
        if not t:
            continue
        x0, x1 = sp['bbox'][0], sp['bbox'][2]
        key = (t, round(x0), round(x1))
        if key in seen:
            continue
        seen.add(key)
        spans.append((x0, x1, t))
    solid = [(a, b) for a, b, t in spans if t.strip()]
    def inside(a, b):
        return any(a >= c - 0.5 and b <= d + 0.5 and (d - c) > (b - a) for c, d in solid)
    spans = [sp for sp in spans if sp[2].strip() or not inside(sp[0], sp[1])]
    out, prev = '', None
    for x0, x1, t in spans:
        if prev is not None and t.strip():
            px0, px1 = prev
            letters = sum('\u0621' <= c <= '\u064A' for c in t)
            if letters >= 2 and x0 >= px1 - 1:       # a whole word span lies to the right: order broken
                return None
        out += t
        if sum('\u0621' <= c <= '\u064A' for c in t) >= 2:
            prev = (x0, x1) if prev is None else (min(prev[0], x0), max(prev[1], x1))
    return out


def clean(s):
    s = s.replace('ﷺ', ' ').replace('اهلل', 'الله').replace('\u0640', '')   # tatweel
    # keep only Arabic letters, marks, superscript alef, punctuation and spaces
    s = re.sub(rf'[^ء-ي{DIA}ٰ\s.,:،؛!؟()«»"\-]', '', s)
    s = re.sub(r'ا([أإآ])ل\1', r'ال\1', s)                  # الإ / الأ drawn as اإلإ
    s = re.sub(r'([أإآ])\1', r'\1', s)                     # doubled hamza-alef glyphs
    s = re.sub(rf'ل([{DIA}]*)إ([{DIA}]*)ى', r'إ\2ل\1ى', s)   # إلى drawn as لإى
    # a mark stranded at the start of a line belongs to the line's last letter
    m = re.match(rf'^\s*([.:،؛!؟)]*)\s*([{DIA}]+)(.*)$', s)
    if m:
        s = m.group(3).rstrip() + m.group(2) + m.group(1)
    return re.sub(r'\s+', ' ', s).strip()


VALID = re.compile(rf'^[ء-ي{DIA}ٰ\s.,:،؛!؟()«»"\-]+$')


def is_valid(s):
    if not VALID.match(s) or '..' in s:          # exercise blanks are not running text
        return False
    for w in s.split():
        core = w.strip('.,:،؛!؟()«»"-')
        if not core:
            continue
        if re.match(rf'^[{DIA}]', core):           # word starting with a mark
            return False
        if re.search(rf'[{DIA}]{{3,}}', core):      # three stacked marks
            return False
        if re.search(r'(.)\1\1', core):             # same letter three times
            return False
    return sum('ء' <= c <= 'ي' for c in s) >= 8


def main(pdf, out):
    doc = pymupdf.open(pdf)
    rows, dropped = [], 0
    for pno, page in enumerate(doc, 1):
        for block in page.get_text('rawdict')['blocks']:
            for line in block.get('lines', []):
                raw = line_text(line)
                if raw is None:
                    dropped += 1
                    continue
                text = clean(raw)
                if sum('ء' <= c <= 'ي' for c in text) < 8:
                    continue
                if is_valid(text):
                    rows.append({'page': pno, 'text': text})
                else:
                    dropped += 1
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=0)
    print(f'{pdf}: kept {len(rows)} lines, dropped {dropped}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
