"""Tier-1 cleaning and tier-2 syllable correction of OCR text (pure functions)."""
import collections
import re
import unicodedata

CASE_MODE = "caps_to_lower"   # "keep" | "lower" | "caps_to_lower"
SEP = " / "
MIN_ALNUM_RATIO = 0.5
_BAD = re.compile(r"[^\w\s\.,;:!?\-–—'\"()&/+%#]")
_WORD = re.compile(r"\w+")
_LETTERS = re.compile(r"[^\W\d_]+")

# đưa dấu thanh về kiểu mới: hoà->hòa, khoẻ->khỏe, thuý->thúy (quý giữ nguyên)
_TONES = ["\u0300", "\u0301", "\u0309", "\u0303", "\u0323"]
_TONE_MAP = {}
for _f in ("o", "O", "u", "U"):
    for _s in (("a", "A", "e", "E") if _f in "oO" else ("y", "Y")):
        for _t in _TONES:
            old = _f + unicodedata.normalize("NFC", _s + _t)
            new = unicodedata.normalize("NFC", _f + _t) + _s
            _TONE_MAP[old] = new

def _fix_word(m):
    w = m.group()
    new = _TONE_MAP.get(w[-2:])
    if new is None:
        return w
    if w[-2] in "uU" and len(w) >= 3 and w[-3] in "qQ":   # quý: u thuộc phụ âm đầu qu
        return w
    return w[:-2] + new

def apply_case(t, mode=None):
    mode = mode or CASE_MODE
    if mode == "lower":
        return t.lower()
    if mode == "caps_to_lower":      # từ IN HOA (>1 ký tự) -> thường, giữ nguyên Từ Viết Hoa Đầu
        return _WORD.sub(lambda m: m.group().lower()
                         if len(m.group()) > 1 and m.group().isupper() else m.group(), t)
    return t

def clean_box(t, mode=None):
    if not isinstance(t, str):
        return ""
    t = unicodedata.normalize("NFC", t).replace("\u00a0", " ")
    t = _BAD.sub(" ", t)
    t = re.sub(r"(.)\1{3,}", r"\1\1", t)          # ký tự lặp >= 4 lần
    t = re.sub(r"\s+", " ", t).strip()
    t = _WORD.sub(_fix_word, t)
    return apply_case(t, mode)

def is_junk(t):
    compact = t.replace(" ", "")
    if not compact:
        return True
    alnum = sum(ch.isalnum() for ch in compact)
    if alnum == 0:
        return True
    return len(compact) > 3 and alnum / len(compact) < MIN_ALNUM_RATIO

def build_text(texts, sep=None, mode=None):
    sep = SEP if sep is None else sep
    out, prev = [], None
    for t in texts:
        t = clean_box(t, mode)
        if not t or is_junk(t):
            continue
        k = t.lower()
        if k == prev:                              # box trùng liền kề
            continue
        out.append(t); prev = k
    return sep.join(out)

# ---------- Tầng 2: sửa âm tiết theo từ điển (chỉ xây từ tập train) ----------
def strip_dia(s):
    s = unicodedata.normalize("NFD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn").lower()

ALPHA = "abcdefghijklmnopqrstuvwxyz"
def edits1(w):
    sp = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    dels  = [a + b[1:] for a, b in sp if b]
    trans = [a + b[1] + b[0] + b[2:] for a, b in sp if len(b) > 1]
    subs  = [a + c + b[1:] for a, b in sp if b for c in ALPHA]
    ins   = [a + c + b for a, b in sp for c in ALPHA]
    return set(dels + trans + subs + ins)

class SyllableFixer:
    def __init__(self, freq, min_freq=3, dominance=3.0, min_len=3):
        self.freq, self.min_freq, self.dom, self.min_len = freq, min_freq, dominance, min_len
        self.smap = collections.defaultdict(list)
        for s, f in freq.items():
            if f >= min_freq:
                self.smap[strip_dia(s)].append((s, f))
        self.cache = {}

    def fix(self, s):
        if s in self.cache:
            return self.cache[s]
        r = s
        if len(s) >= self.min_len and s not in self.freq:
            key = strip_dia(s)
            cands = list(self.smap.get(key, []))
            if not cands and len(key) >= 4:
                for k in edits1(key):
                    cands += self.smap.get(k, [])
            if cands:
                cands.sort(key=lambda x: -x[1])
                f2 = cands[1][1] if len(cands) > 1 else 0
                if cands[0][1] >= self.dom * f2:   # chỉ sửa khi 1 ứng viên áp đảo
                    r = cands[0][0]
        self.cache[s] = r
        return r

    def fix_text(self, text):
        def rep(m):
            w = m.group(); lw = w.lower(); nw = self.fix(lw)
            if nw == lw:
                return w
            return nw.upper() if w.isupper() and len(w) > 1 else (nw.capitalize() if w[0].isupper() else nw)
        return _LETTERS.sub(rep, text)

def build_freq(texts):
    c = collections.Counter()
    for t in texts:
        t = _WORD.sub(_fix_word, unicodedata.normalize("NFC", t).lower())   # same tone placement as clean_box
        c.update(_LETTERS.findall(t))
    return c
