"""Crawl Fahasa listing pages -> urls.csv (resumable)."""
import csv
import re
import time
import unicodedata
from urllib.parse import urlencode, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup

LISTING_FIELDS = [
    "product_id", "title", "product_url",
    "current_price_vnd", "list_price_vnd", "discount_percent",
    "rating", "review_count", "image_url", "source_page",
]

BLOCKED_PREFIXES = (
    "/checkout/cart/", "/customer/account/", "/tryout/history/",
    "/customer/address/", "/sales/order/history/", "/tryout/voucher/",
    "/tryout/seriesbook/", "/review/customer/", "/customer/notification/",
    "/newsletter/manage/", "/onestepcheckout/index", "/checkout/onepage/",
)
PRICE_RE = re.compile(r"(?<!\d)(\d[\d.,\s]*)\s*(?:₫|đ|VND)", re.I)
ID_RE = re.compile(r"(?:product-price-|product-|item-)(\d{4,})", re.I)

# Header giả lập trình duyệt thật
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/129.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Cache-Control": "max-age=0",
}


def clean(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()


def allowed_url(url, allow_subdomains=False):
    p = urlsplit(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        return False
    host = p.hostname.lower()
    host_ok = host in ("www.fahasa.com", "fahasa.com")
    if allow_subdomains:
        host_ok = host_ok or host.endswith(".fahasa.com")
    return host_ok and not any(p.path.startswith(prefix) for prefix in BLOCKED_PREFIXES)


def canonical_url(url):
    p = urlsplit(url)
    return urlunsplit((p.scheme, p.netloc, p.path, "", ""))


def int_price(text):
    text = text.replace("\xa0", " ")
    match = PRICE_RE.search(text)
    if not match:
        return None
    digits = re.sub(r"\D", "", match.group(1))
    try:
        return int(digits) if digits else None
    except ValueError:
        return None


def page_url(listing, page, limit, order):
    return listing + "?" + urlencode({"order": order, "limit": limit, "p": page})


def fetch(session, url, timeout, allow_subdomains=False):
    if not allowed_url(url, allow_subdomains):
        raise ValueError(f"Blocked URL: {url}")
    last_error = None
    for attempt in range(5):
        try:
            resp = session.get(url, timeout=timeout)
            if resp.status_code in (404, 410):
                raise Exception(f"HTTP {resp.status_code}")
            if resp.status_code in (403, 429, 500, 502, 503, 504):
                last_error = Exception(f"HTTP {resp.status_code}")
                wait = min(45, 3 ** attempt)
                print(f"  → bị chặn ({resp.status_code}), chờ {wait}s rồi thử lại...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp
        except Exception as e:
            last_error = e
            time.sleep(min(15, 2 ** attempt))
    raise RuntimeError(f"Could not fetch {url}: {last_error}")


def find_cards(soup):
    selectors = (
        "#products-list li.item", "#products-list .item", "ul.products-grid li",
        ".products-grid li.item", ".products-grid .item", ".category-products li.item",
        ".category-products .item", ".product-items .product-item", ".product-item",
    )
    seen = set()
    for selector in selectors:
        nodes = soup.select(selector)
        usable = [n for n in nodes if id(n) not in seen]
        if len(usable) >= 2:
            for n in usable:
                seen.add(id(n))
            return usable
    out = []
    for node in soup.select("li, div"):
        if not node.select_one(".price, [class*=price]"):
            continue
        if any(a.get("href", "").endswith(".html") for a in node.select("a[href]")):
            out.append(node)
    return [n for n in out if len(n.select('a[href$=".html"]')) <= 5]


def card_product_link(card, current_url):
    candidates = []
    for a in card.select("a[href]"):
        href = urljoin(current_url, a.get("href", ""))
        if not allowed_url(href):
            continue
        path = urlsplit(href).path.lower()
        if not path.endswith(".html") or path.rstrip("/") == "/all-category.html":
            continue
        candidates.append((canonical_url(href), a))
    unique = {}
    for href, a in candidates:
        unique.setdefault(href, a)
    return next(iter(unique.items())) if unique else None


def is_series_url(url):
    return "seriesbook-index-series-id" in url


def extract_product_id(card, product_url):
    for node in [card, *card.select("[id], [data-product-id], [data-productid], [data-id]")]:
        for attr in ("data-product-id", "data-productid", "data-id", "id"):
            value = str(node.get(attr) or "")
            match = ID_RE.search(value)
            if match:
                return match.group(1)
            if re.fullmatch(r"\d{4,}", value):
                return value
    match = re.search(r"-(\d{5,})(?:\.html|/|$)", urlsplit(product_url).path)
    return match.group(1) if match else ""


def parse_card(card, current_url):
    link = card_product_link(card, current_url)
    if not link:
        return {}
    product_url, title_anchor = link
    title = ""
    for sel in (".product-name a", ".product-name", ".product-title", "h2 a", "h3 a", "a[title]"):
        el = card.select_one(sel)
        if el:
            title = clean(el.get("title") or el.get_text(" ", strip=True))
            if title:
                break
    title = title or clean(title_anchor.get("title") or title_anchor.get_text(" ", strip=True))
    if not title:
        img = card.select_one("img[alt]")
        title = clean(img.get("alt")) if img else ""

    price_texts = []
    for node in card.select(".price, [class*=price]"):
        t = clean(node.get_text(" ", strip=True))
        if t and t not in price_texts:
            price_texts.append(t)

    current_price = None
    for sel in (".special-price .price", ".regular-price .price", ".price-box .price", ".price"):
        node = card.select_one(sel)
        if node and int_price(node.get_text(" ", strip=True)) is not None:
            current_price = int_price(node.get_text(" ", strip=True))
            break
    amounts = [n for n in (int_price(t) for t in price_texts) if n is not None]
    if current_price is None and amounts:
        current_price = min(amounts)
    list_price = max(amounts) if amounts else None
    if current_price is not None and list_price == current_price and len(amounts) == 1:
        list_price = None

    discount = ""
    m = re.search(r"(-?\s*\d{1,3})\s*%", clean(card.get_text(" ", strip=True)))
    if m:
        discount = m.group(1).replace(" ", "")

    rating = ""
    rnode = card.select_one(".ratings .rating, .rating-box, [class*=rating]")
    if rnode:
        rating = clean(rnode.get("title") or rnode.get_text(" ", strip=True))

    reviews = ""
    m = re.search(r"(\d+)\s*(?:đánh giá|lượt đánh giá|reviews?)", clean(card.get_text(" ", strip=True)), re.I)
    if m:
        reviews = m.group(1)

    image_url = ""
    img = card.select_one("img[src], img[data-src], img[data-original]")
    if img:
        image_url = urljoin(current_url, img.get("data-src") or img.get("data-original") or img.get("src") or "")

    return {
        "product_id": extract_product_id(card, product_url),
        "title": title,
        "product_url": product_url,
        "current_price_vnd": str(current_price or ""),
        "list_price_vnd": str(list_price or ""),
        "discount_percent": discount,
        "rating": rating,
        "review_count": reviews,
        "image_url": image_url,
        "source_page": current_url,
    }

def run(ctx):
    cfg = ctx.config["collection"]["listing"]
    output = ctx.restore("urls.csv")
    session = requests.Session()
    session.headers.update(HEADERS)
    seen = set()
    new_file = not output.exists() or output.stat().st_size == 0
    if not new_file:
        with output.open(encoding="utf-8-sig") as f:
            seen = {r["product_url"] for r in csv.DictReader(f) if r.get("product_url")}
    page, previous = cfg["start_page"], set()
    with output.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=LISTING_FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        while not (cfg["max_pages"] and page > cfg["max_pages"]):
            url = page_url(cfg["url"], page, cfg["page_size"], cfg["order"])
            try:
                resp = fetch(session, url, cfg["timeout"])
            except Exception as e:
                print(f"ERROR page {page}: {e}")
                return False
            soup = BeautifulSoup(resp.content, "lxml")
            parsed = [parse_card(c, resp.url) for c in find_cards(soup)]
            parsed = [r for r in parsed if r.get("product_url") and r.get("title")]
            urls = {r["product_url"] for r in parsed}
            if not parsed or (page > 1 and urls == previous):
                break
            added = 0
            for row in parsed:
                if not is_series_url(row["product_url"]) and row["product_url"] not in seen:
                    writer.writerow(row)
                    seen.add(row["product_url"])
                    added += 1
            f.flush()
            print(f"page {page}: new={added} total={len(seen)}")
            previous = urls
            page += 1
            time.sleep(cfg["delay"])
    return bool(seen)
