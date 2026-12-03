"""Scrape product detail pages (sharded, resumable) and merge the shards."""
import csv
import re
import time
import unicodedata

import pandas as pd
import requests
from bs4 import BeautifulSoup

FIELDS = [
    "product_id", "sku", "title", "product_url",
    "author", "translator", "publisher", "supplier",
    "year_published", "language", "page_count", "cover_type",
    "weight_gram", "dimensions", "age_range", "bestseller_rank",
    "category_l1", "category_l2",
    "current_price_vnd", "list_price_vnd", "discount_percent",
    "rating", "review_count", "sold_quantity",
    "image_url", "image_path", "source_page",
]

DETAIL_LABELS = {
    "mã hàng": "sku", "độ tuổi": "age_range",
    "tên nhà cung cấp": "supplier", "nhà cung cấp": "supplier",
    "tác giả": "author", "người dịch": "translator",
    "nxb": "publisher", "nhà xuất bản": "publisher",
    "năm xb": "year_published", "ngôn ngữ": "language",
    "trọng lượng (gr)": "weight_gram", "trọng lượng": "weight_gram",
    "kích thước bao bì": "dimensions", "số trang": "page_count",
    "hình thức": "cover_type", "sản phẩm bán chạy nhất": "bestseller_rank",
}

ROOT_CRUMBS = {unicodedata.normalize("NFC", s) for s in ("trang chủ", "sách tiếng việt", "sách trong nước")}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/129.0.0.0 Safari/537.36",
    "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.8",
}

TIMEOUT = 30

def clean(t):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t or "")).strip()


def fetch(session, url):
    for attempt in range(4):
        try:
            r = session.get(url, timeout=TIMEOUT)
            if r.status_code in (404, 410):
                raise FileNotFoundError(f"HTTP {r.status_code}")
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(30, 2 ** (attempt + 1)))
                continue
            r.raise_for_status()
            return r
        except FileNotFoundError:
            raise
        except Exception:
            time.sleep(min(10, 2 ** attempt))
    raise RuntimeError(f"Fetch failed: {url}")


def cell_value(td):
    links = [clean(a.get_text(" ", strip=True)) for a in td.select("a")]
    links = list(dict.fromkeys(x for x in links if x))
    return "; ".join(links) if links else clean(td.get_text(" ", strip=True))


def parse_detail(soup):
    out = {k: "" for k in [
        "sku", "author", "publisher", "supplier", "translator",
        "year_published", "language", "weight_gram", "dimensions",
        "page_count", "cover_type", "age_range", "bestseller_rank",
        "sold_quantity", "category_l1", "category_l2", "cover_url"
    ]}
    for th in soup.select("th"):
        key = DETAIL_LABELS.get(clean(th.get_text(" ", strip=True)).rstrip(":").casefold())
        if key and not out[key]:
            td = th.find_next_sibling("td")
            if td:
                out[key] = cell_value(td)

    if not out["supplier"]:
        a = soup.select_one("div.product-view-sa-supplier a")
        if a:
            out["supplier"] = clean(a.get_text(" ", strip=True))
    if not out["author"]:
        box = soup.select_one("div.product-view-sa-author")
        if box:
            out["author"] = re.sub(r"^\s*Tác giả\s*:?\s*", "", clean(box.get_text(" ", strip=True)), flags=re.I)

    sold = soup.select_one(".product-view-sold-qty .product-view-qty-num")
    if sold:
        out["sold_quantity"] = clean(sold.get_text(" ", strip=True))

    ol = soup.select_one("#ves-breadcrumbs ol.breadcrumb") or soup.select_one("ol.breadcrumb")
    if ol:
        crumbs = []
        for li in ol.find_all("li", recursive=False):
            a = li.find("a")
            if a:
                t = clean(a.get_text(" ", strip=True))
                if t:
                    crumbs.append(t)
        while crumbs and crumbs[0].casefold() in ROOT_CRUMBS:
            crumbs.pop(0)
        if crumbs:
            out["category_l1"] = crumbs[0]
        if len(crumbs) >= 2:
            out["category_l2"] = crumbs[1]

    meta = soup.find("meta", property="og:image")
    cover = clean(meta.get("content")) if meta else ""
    if "/media/catalog/product/" in cover:
        out["cover_url"] = cover
    return out

def run(ctx):
    global TIMEOUT
    cfg = ctx.config["collection"]["details"]
    TIMEOUT = cfg["timeout"]
    output = ctx.restore(f"details_shard{cfg['shard_id']}.csv")
    with ctx.artifact("urls").open(encoding="utf-8-sig") as f:
        rows = [r for i, r in enumerate(csv.DictReader(f)) if i % cfg["num_shards"] == cfg["shard_id"]]
    session = requests.Session()
    session.headers.update(HEADERS)
    new_file = not output.exists() or output.stat().st_size == 0
    seen = set()
    if not new_file:
        with output.open(encoding="utf-8-sig") as f:
            seen = {r["product_url"] for r in csv.DictReader(f) if r.get("product_url")}
    errors = 0
    with output.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        for i, row in enumerate(rows, 1):
            url = row.get("product_url", "")
            if not url or url in seen:
                continue
            try:
                detail = parse_detail(BeautifulSoup(fetch(session, url).content, "lxml"))
            except FileNotFoundError:
                print(f"  [{i}] 404, skipped")
                continue
            except Exception as e:
                errors += 1
                print(f"  [{i}] error: {e}")
                if errors >= cfg["max_errors"]:
                    print("too many consecutive errors")
                    return False
                time.sleep(cfg["delay"] * 2)
                continue
            errors = 0
            for k in set(FIELDS) & set(detail):
                row[k] = detail[k]
            row["image_url"] = detail.get("cover_url") or row.get("image_url", "")
            row["image_path"] = ""
            writer.writerow(row)
            f.flush()
            seen.add(url)
            if len(seen) % 30 == 0:
                print(f"  {len(seen)} books ({i}/{len(rows)})")
            time.sleep(cfg["delay"])
    return True


def merge(ctx):
    n = ctx.config["collection"]["details"]["num_shards"]
    files = [ctx.find(f"details_shard{i}.csv") for i in range(n)]
    if not all(files):
        print("missing detail shards:", [i for i, f in enumerate(files) if not f])
        return False
    df = pd.concat([pd.read_csv(f, dtype=str, encoding="utf-8-sig") for f in files])
    df.drop_duplicates("product_url").to_csv(ctx.artifact_out("full_data"), index=False, encoding="utf-8-sig")
    return True
