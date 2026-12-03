"""Download cover images (sharded, resumable) -> images_shard{i}.zip"""
import csv
import random
import re
import time
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/129.0.0.0 Safari/537.36"
    ),
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    "Referer": "https://www.fahasa.com/",
}


def safe_name(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text, flags=re.UNICODE).strip("._") or "unknown"


def image_filename(row: dict, image_url: str) -> str:
    stem = (
        (row.get("sku") or "").strip()
        or (row.get("product_id") or "").strip()
        or Path(urlsplit(row.get("product_url", "")).path).stem
        or "unknown"
    )
    if isinstance(stem, float) or (isinstance(stem, str) and stem.endswith(".0")):
        try:
            stem = str(int(float(stem)))
        except Exception:
            pass
    stem = safe_name(str(stem))
    ext = Path(urlsplit(image_url).path).suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
        ext = ".jpg"
    return stem + ext


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def is_good_image_url(url: str) -> bool:
    return bool(url) and url.startswith("http")


def zip_images(image_dir: Path, zip_path: Path) -> int:
    """Nén toàn bộ ảnh trong image_dir thành zip_path. Trả về số file đã nén."""
    count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(image_dir.iterdir()):
            if p.is_file():
                zf.write(p, arcname=p.name)
                count += 1
    return count

def run(ctx):
    cfg = ctx.config["collection"]["images"]
    shard = cfg["shard_id"]
    zip_path = ctx.restore(f"images_shard{shard}.zip")
    folder = ctx.work_dir / f"images_shard{shard}"
    folder.mkdir(parents=True, exist_ok=True)
    if zip_path.exists() and not ctx.force:
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(folder)
    rows = [r for i, r in enumerate(load_rows(ctx.artifact("full_data")))
            if i % cfg["num_shards"] == shard]
    session = requests.Session()
    session.headers.update(HEADERS)
    errors, complete = 0, True
    for i, row in enumerate(rows, 1):
        url = (row.get("image_url") or "").strip()
        if not is_good_image_url(url):
            continue
        dest = folder / image_filename(row, url)
        if dest.exists() and dest.stat().st_size > 0:
            continue
        try:
            resp = session.get(url, timeout=cfg["timeout"])
            if resp.status_code != 200 or not resp.headers.get("Content-Type", "").startswith("image/"):
                raise RuntimeError(f"HTTP {resp.status_code}")
            dest.write_bytes(resp.content)
            errors = 0
        except Exception as e:
            errors += 1
            print(f"  [{i}/{len(rows)}] error: {e}")
            if errors >= cfg["max_consecutive_errors"]:
                complete = False
                break
        time.sleep(random.uniform(cfg["delay_min"], cfg["delay_max"]))
    print("zipped images:", zip_images(folder, zip_path))
    return complete
