"""Look up DDC numbers in the National Library of Vietnam OPAC (sharded, resumable)."""
import os
import re
import time

import pandas as pd
import requests

from .ddc_matching import author_known, choose, parse, title_parts, title_queries

BASE = "https://opac.nlv.gov.vn"
COLUMNS = ["product_id", "sku", "ddc", "title", "author", "publisher", "supplier",
           "category_l1", "category_l2"]


class Opac:
    def __init__(self, delay, retries):
        self.delay, self.retries, self.last = delay, retries, 0.0
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "Mozilla/5.0"
        # secrets come from the environment, never from the repository
        if os.environ.get("OPAC_COOKIE"):
            self.session.headers["Cookie"] = os.environ["OPAC_COOKIE"]
        page = self.session.get(BASE + "/", timeout=30).text
        self.token = os.environ.get("OPAC_TOKEN") or (re.search(r"CfDJ8[\w-]{50,}", page) or [""])[0]

    def fetch(self, title):
        body = {"type": "quick", "page": 1, "pageSize": 10, "hasFacetFilter": True,
                "request": {"searchBy": [["option", "qs"], ["keyword", title]],
                            "sortBy": [["year_pub", "desc"]], "filterBy": []}}
        for attempt in range(self.retries + 1):
            elapsed = time.monotonic() - self.last
            if elapsed < self.delay:
                time.sleep(self.delay - elapsed)
            try:
                self.last = time.monotonic()
                r = self.session.post(BASE + "/Search", json=body, timeout=30,
                                      headers={"requestverificationtoken": self.token,
                                               "origin": BASE, "referer": BASE + "/tim-kiem"})
                if r.status_code == 429 and attempt < self.retries:
                    try:
                        wait = float(r.headers.get("Retry-After", ""))
                    except ValueError:
                        wait = 45 * (2 ** attempt)
                    wait = min(max(wait, 10), 300)
                    print(f"HTTP 429, sleeping {wait:.0f}s")
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                return r.text
            except requests.exceptions.HTTPError:
                raise
            except requests.exceptions.RequestException:
                if attempt == self.retries:
                    raise
                time.sleep(10 * (attempt + 1))
        return ""

    def collect(self, queries):
        rows, seen = [], set()
        for q in queries:
            for r in parse(self.fetch(q)):
                if tuple(r) not in seen:
                    seen.add(tuple(r))
                    rows.append(r)
        return rows

    def lookup(self, title, author=""):
        rows = self.collect(title_queries(title))
        best = choose(title, author, rows)
        if not best and author_known(author):
            first = str(author).split(",")[0].split(";")[0].strip()
            rows += self.collect([f"{title_parts(title)[1]} {first}"])
            best = choose(title, author, rows)
        return best

def run(ctx):
    cfg = ctx.config["preprocessing"]["ddc"]
    output = ctx.restore(f"ddc_shard{cfg['shard_id']}.csv")
    books = pd.read_csv(ctx.artifact("full_data"), dtype=str, encoding="utf-8-sig", keep_default_na=False)
    books = books.iloc[cfg["shard_id"]::cfg["num_shards"]]
    done = set()
    if output.exists():
        done = set(pd.read_csv(output, dtype=str, keep_default_na=False)["product_id"])
    todo = books[~books["product_id"].isin(done)]
    limited = cfg["limit"] is not None and cfg["limit"] < len(todo)
    if limited:
        todo = todo.head(cfg["limit"])
    if not output.exists():
        pd.DataFrame(columns=COLUMNS).to_csv(output, index=False, encoding="utf-8")
    opac = Opac(cfg["request_delay"], cfg["max_retries"]) if len(todo) else None
    failed = 0
    for n, row in enumerate(todo.to_dict("records"), 1):
        try:
            best = opac.lookup(row["title"], row.get("author", "")) if row["title"].strip() else None
        except Exception as e:
            failed += 1
            print(f"[{n}/{len(todo)}] error: {e}")
            continue
        record = {c: row.get(c, "") for c in COLUMNS}
        record["ddc"] = best[-1] if best else ""
        pd.DataFrame([record], columns=COLUMNS).to_csv(output, mode="a", header=False, index=False,
                                                       encoding="utf-8")
        print(f"[{n}/{len(todo)}] {row['title']} -> {record['ddc'] or 'no match'}")
    return not failed and not limited


def merge(ctx):
    n = ctx.config["preprocessing"]["ddc"]["num_shards"]
    files = [ctx.find(f"ddc_shard{i}.csv") for i in range(n)]
    if not all(files):
        print("missing DDC shards:", [i for i, f in enumerate(files) if not f])
        return False
    df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files])
    df = df[df["ddc"].str.strip() != ""].drop_duplicates("product_id")
    df.to_csv(ctx.artifact_out("matched_ddc"), index=False, encoding="utf-8")
    return True
