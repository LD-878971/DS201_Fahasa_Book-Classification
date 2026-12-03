"""Keep related books in one split: same series, same 13-digit code, same cover file."""
import hashlib
import random
import re
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

BRACKETS = re.compile(r"\([^)]*\)|\[[^\]]*\]")
EDITION = re.compile(r"\s*[-–—+:]\s*(?:tặng|kèm|bản |phiên bản|ấn bản|bìa |khổ |tái bản|hộp ).*$")
VOLUME = re.compile(r"\b(?:tập|quyển|vol|volume|phần|số)\s*\.?\s*\d+\b.*$")
SEGMENT = re.compile(r"\s[-–—]\s|:\s")
CODE13 = re.compile(r"^(?:combo-)?(\d{13})", re.I)


def _letters(text):
    return re.sub(r"[\W\d_]+", " ", text).strip()


def _plain(title):
    return BRACKETS.sub(" ", unicodedata.normalize("NFC", str(title)).lower()).strip()


def series_key(title):
    """Title without edition/gift notes, volume number and digits."""
    return _letters(VOLUME.sub("", EDITION.sub("", _plain(title))))


def series_prefix(title, min_words=3):
    """'Series name - Story name' -> 'series name'. Short prefixes are too generic to use."""
    parts = SEGMENT.split(_plain(title))
    key = _letters(parts[0]) if len(parts) > 1 else ""
    return key if len(key.split()) >= min_words else ""


def code13(sku):
    """Leading 13-digit code, shared by variants such as -khongqua, -tb2025 or combo-<code>-..."""
    match = CODE13.match(str(sku).strip())
    return match.group(1) if match else ""


def cover_hashes(skus, image_index):
    """{sku: md5 of the cover file} for the SKUs that have an image."""
    def digest(sku):
        path = image_index.get(sku.strip().upper())
        if not path:
            return sku, None
        with open(path, "rb") as f:
            return sku, hashlib.md5(f.read()).hexdigest()

    with ThreadPoolExecutor(8) as pool:
        return {sku: h for sku, h in pool.map(digest, skus) if h}


def near_keys(keys, similarity, min_words):
    """Pairs of almost identical series names (reordered words, "lớp", small spelling changes)."""
    keys = sorted({k for k in keys if len(k.split()) >= min_words})
    if len(keys) < 2:
        return []
    x = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(keys)
    pairs = []
    for start in range(0, len(keys), 500):
        s = (x[start:start + 500] @ x.T).tocoo()
        pairs += [(keys[start + i], keys[j]) for i, j, v in zip(s.row, s.col, s.data)
                  if v >= similarity and j > start + i]
    return pairs


def group_books(books, hashes=None, min_words=3, min_books=5, similarity=0.9, similar_min_words=4):
    """Connected components over all shared keys. Returns one group id (a SKU) per row."""
    hashes = hashes or {}
    skus = books["sku"].tolist()
    prefixes = [series_prefix(t, min_words) for t in books["title"]]
    frequent = {p for p, n in Counter(prefixes).items() if p and n >= min_books}
    parent = list(range(len(skus)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    names = [series_key(t) for t in books["title"]]
    for i, (sku, name, prefix) in enumerate(zip(skus, names, prefixes)):
        keys = [("title", name), ("title", prefix if prefix in frequent else ""),
                ("code", code13(sku)), ("cover", hashes.get(sku, ""))]
        for key in keys:
            if key[1]:
                parent[find(i)] = find(first.setdefault(key, i))
    for a, b in near_keys(names, similarity, similar_min_words):
        parent[find(first[("title", a)])] = find(first[("title", b)])
    smallest = {}
    for i, sku in enumerate(skus):
        root = find(i)
        smallest[root] = min(sku, smallest.get(root, sku))
    return pd.Series([smallest[find(i)] for i in range(len(skus))], index=books.index)


def assign_split(labels, groups, ratio, seed, max_eval_group):
    """Give every group to one split while keeping split sizes and class shares close to `ratio`.

    Groups larger than `max_eval_group` always go to train, so that one huge series cannot
    dominate val or test.
    """
    names = list(ratio)                      # train first: it wins ties
    counts = pd.crosstab(groups, labels)
    total = counts.sum()
    target = {s: {c: ratio[s] * total[c] for c in counts.columns} for s in names}
    current = {s: Counter() for s in names}
    order = list(counts.index)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -counts.loc[g].sum())
    rows = dict(zip(counts.index, counts.to_dict("records")))
    chosen = {}
    for g in order:
        row = {c: n for c, n in rows[g].items() if n}
        if sum(row.values()) > max_eval_group:
            split = "train"
        else:       # the split that is relatively furthest below target for these classes
            split = max(names, key=lambda s: sum(n * (target[s][c] - current[s][c]) / target[s][c]
                                                 for c, n in row.items()))
        chosen[g] = split
        current[split].update(row)
    return groups.map(chosen)
