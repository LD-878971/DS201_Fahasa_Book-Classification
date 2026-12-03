"""Parse OPAC results and match them to a Fahasa title/author (pure functions)."""
import html as html_lib
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

import pandas as pd
from bs4 import BeautifulSoup

def split_pub(s):
    s = s.split(": ", 1)[-1]
    name, _, tail = s.rpartition(", ")
    year = re.search(r"\d{4}", tail or s)
    return name.strip(" ,;"), year.group() if year else ""

def parse(html):
    soup = BeautifulSoup(html, "html.parser")
    has_pub = lambda el: len(el.find_all(string=re.compile("Thông tin xuất bản")))
    rows = []
    for node in soup.find_all(string=re.compile("Thông tin xuất bản")):
        card = node.parent
        for _ in range(6):
            if card.parent and has_pub(card.parent) == 1 and "Bộ lọc" not in card.parent.get_text():
                card = card.parent
        flat = card.get_text(" ", strip=True)
        head = next((h for h in card.find_all(re.compile(r"^h[1-6]$")) if "Bộ lọc" not in h.get_text()), None)
        title = head.get_text(" ", strip=True) if head else next(
            (l for l in card.get_text("\n", strip=True).split("\n") if not l.isdigit()), "")
        author = (re.search(r"Tác giả:\s*(.*?)\s*Thông tin xuất bản:", flat) or [None, ""])[1]
        pub = (re.search(r"Thông tin xuất bản:\s*(.*?)\s*(?:Phân loại:|Thông tin vật lý:|Tóm tắt:|$)", flat) or [None, ""])[1]
        ddc = (re.search(r"Phân loại:\s*(\S+)", flat) or [None, ""])[1].split("/")[0].strip(" ,;")
        publisher, year = split_pub(pub)
        rows.append([title, author, publisher, year, ddc])
    return rows

MATCH_THRESHOLD = 0.85
LOOSE_THRESHOLD = 0.6
AUTHOR_LOOSE_THRESHOLD = 0.5   # nhan đề chỉ cần gần giống nếu trùng ít nhất 1 tác giả
CONSENSUS = 0.8                # sách giáo khoa: ≥80% bản OPAC cùng nhóm DDC (3 số đầu)

def normalize_text(text):
    if pd.isna(text):
        return ""
    text = html_lib.unescape(str(text))
    text = unicodedata.normalize("NFC", text)
    text = text.casefold()
    text = re.sub(r'[_\s]+', ' ', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def title_parts(title):
    """Trả về (nhan đề đầy đủ đã làm sạch, nhan đề chính, nhan đề chính + tập)."""
    t = html_lib.unescape(str(title))
    t = re.sub(r'\s*[\(\[][^)\]]*[\)\]]', '', t)  # bỏ mọi ngoặc
    t = re.sub(r'\s*[-–—+]\s*(?:tặng kèm|kèm|bản đặc biệt|bản nâng cấp|bản sưu tầm|bìa cứng|bìa mềm)\b.*$',
               '', t, flags=re.I)
    core = t.strip(" -–—:|")
    parts = re.split(r'\s[-–—]\s', core)
    vol = next((p for p in parts if re.fullmatch(r'tập\s*\d+', p, flags=re.I)), "")
    return core, parts[0], f"{parts[0]} {vol}".strip()

def title_queries(title, max_queries=3):
    if pd.isna(title) or not str(title).strip():
        return []
    result, seen = [], set()
    for q in title_parts(title):
        key = normalize_text(q)
        if key and key not in seen:
            seen.add(key)
            result.append(q)
    return result[:max_queries]

VOLUME = r'\b(?:tập|t|quyển|số|phần|vol|volume)\s*\d+\b'

def key_nums(s):
    s = re.sub(VOLUME, ' ', s)                 # bỏ số tập
    s = re.sub(r'\b(?:19|20)\d{2}\b', ' ', s)  # bỏ năm
    return set(re.findall(r'\d+', s))

# ---------- So khớp nhan đề (OPAC: so cả nhan đề đầy đủ lẫn phần trước dấu ":" / " - " / "/") ----------
def opac_title_forms(o):
    main = re.split(r'\s*(?::|/|\s[-–—]\s)\s*', html_lib.unescape(str(o)), maxsplit=1)[0]
    return {f for f in (normalize_text(o), normalize_text(main)) if f}

def match_score(f, o, check_nums=True, use_main=True):
    core, main, _ = (normalize_text(x) for x in title_parts(f))
    best = 0
    for b in opac_title_forms(o):
        if check_nums and key_nums(core) != key_nums(b):
            continue
        best = max(best, max(SequenceMatcher(None, a, b).ratio() for a in ((core, main) if use_main else (core,))))
    return best

def loose_score(f, o, check_nums=True):
    core = normalize_text(title_parts(f)[0])
    ta = set(core.split())
    if len(ta) < 3:
        return 0
    best = 0
    for b in opac_title_forms(o):
        if check_nums and key_nums(core) != key_nums(b):
            continue
        best = max(best, len(ta & set(b.split())) / len(ta))
    return best

# ---------- So khớp tác giả: chỉ cần trùng 1 người ----------
GENERIC_AUTHORS = {"nhieu tac gia", "nhieu nguoi", "nhom tac gia", "khuyet danh"}

def fold(text):
    t = unicodedata.normalize("NFD", normalize_text(text))
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")  # bỏ dấu (Thuý/Thúy)
    return t.replace("đ", "d")

def author_names(a, opac=False):
    """Tách thành danh sách tập từ của từng tác giả (OPAC tách bằng ';' vì có dạng 'Họ, Tên')."""
    if a is None or pd.isna(a):
        return []
    sep = r'\s*;\s*' if opac else r'\s*(?:,|;|&|\bvà\b)\s*'
    out = []
    for p in re.split(sep, str(a)):
        f = fold(p)
        if f and f not in GENERIC_AUTHORS:
            out.append(set(f.split()))
    return out

def same_person(x, y):
    m = min(len(x), len(y))
    return x == y or (m >= 2 and len(x & y) / m >= 0.75)

def author_known(fahasa_author):
    return bool(author_names(fahasa_author))

def author_ok(fahasa_author, opac_author):
    fa, oa = author_names(fahasa_author), author_names(opac_author, opac=True)
    return any(same_person(x, y) for x in fa for y in oa)

# ---------- Sách giáo khoa / sách bài tập: chấp nhận khi các bản OPAC đồng thuận về DDC ----------
TEXTBOOK = re.compile(
    r'\b(?:lớp \d+|(?:toán|văn|ngữ văn|tiếng anh|tiếng việt|vật lý|hóa học|sinh học|lịch sử|địa lý|tin học|khoa học) \d{1,2}'
    r'|global success|giáo khoa|giáo trình|bài tập|vở|học tốt|ôn luyện|luyện thi|nguyên lý'
    r'|kết nối tri thức|chân trời sáng tạo|cánh diều)\b')

def title_rank(title, row, author_match):
    s, l = match_score(title, row[0]), loose_score(title, row[0])
    if s >= MATCH_THRESHOLD: return 2 + s
    if l >= LOOSE_THRESHOLD: return 1 + l
    if author_match:                      # trùng tác giả → nới lỏng nhan đề
        if l >= AUTHOR_LOOSE_THRESHOLD: return l
        sim = max(match_score(title, row[0], False, False), loose_score(title, row[0], False))  # bỏ qua số
        if sim >= 0.7: return sim
    return 0

def choose(title, author, rows):
    known = author_known(author)
    scored = []
    for r in rows:
        if not r[-1]:
            continue
        am = known and author_ok(author, r[1])
        rk = title_rank(title, r, am)
        if rk:
            scored.append((rk + am, r, am))   # trùng tác giả cộng thêm 1 điểm
    if not scored:
        return None
    if not known:                             # không có tác giả để kiểm tra → chỉ dựa nhan đề
        return max(scored, key=lambda x: x[0])[1]
    matched = [x for x in scored if x[2]]
    if matched:
        return max(matched, key=lambda x: x[0])[1]
    # Có tác giả nhưng không bản OPAC nào trùng: chỉ nhận sách giáo khoa khi DDC đồng thuận
    if TEXTBOOK.search(normalize_text(title)) and len(scored) >= 2:
        cls = lambda x: x[1][-1].split(".")[0]
        top, n = Counter(cls(x) for x in scored).most_common(1)[0]
        if n / len(scored) >= CONSENSUS:
            return max((x for x in scored if cls(x) == top), key=lambda x: x[0])[1]
    return None
