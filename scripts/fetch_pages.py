"""Save DrivenData pages (logged in) as text so a cloud session can read them.

Usage: DRIVENDATA_EMAIL=... DRIVENDATA_PASSWORD=... python scripts/fetch_pages.py <out_dir> <url> [...]
Each page is saved as <slug>.txt (visible text) and <slug>.links.txt (href + link text).
Paths like /competitions/306/... are resolved against DD_BASE_URL (default https://www.drivendata.org).
Login is skipped when no credentials are set (public pages only).
"""

import os
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = os.environ.get("DD_BASE_URL", "https://www.drivendata.org").rstrip("/")
# DD_QUIET=1: print no page names, URLs or errors (the repo is public, so Actions logs are public).
QUIET = os.environ.get("DD_QUIET") == "1"


def slug(url: str) -> str:
    s = re.sub(r"^https?://", "", url).strip("/")
    return re.sub(r"[^A-Za-z0-9]+", "_", s)[:120] or "page"


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    urls = [u if u.startswith("http") else BASE + u for u in sys.argv[2:]]
    email, pw = os.environ.get("DRIVENDATA_EMAIL"), os.environ.get("DRIVENDATA_PASSWORD")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_context().new_page()
        if email and pw:
            page.goto(f"{BASE}/accounts/login/")
            page.fill("#id_login", email)
            page.fill("#id_password", pw)
            page.click('button[type="submit"]')
            page.wait_for_load_state("networkidle")
            print("login:", "ok" if "/accounts/login/" not in page.url else "FAILED")
        for url in urls:
            try:
                if url.lower().split("?")[0].endswith((".pdf", "/resource/2274")) or "/resource/" in url:
                    # documents: download the file as-is (text is extracted on the cloud side)
                    r = page.request.get(url, timeout=60000)
                    ct = r.headers.get("content-type", "")
                    ext = ".pdf" if "pdf" in ct else ".html" if "html" in ct else ".bin"
                    (out / f"{slug(url)}{ext}").write_bytes(r.body())
                    print("saved a document" if QUIET else f"saved {slug(url)}{ext} ({ct}, {len(r.body())} bytes)")
                    if "html" not in ct:
                        continue
                page.goto(url, timeout=60000)
                page.wait_for_load_state("networkidle")
                text = page.inner_text("body")
                links = page.eval_on_selector_all(
                    "a[href]", "els => els.map(e => e.href + '\\t' + e.innerText.trim().replace(/\\s+/g,' '))")
                # signed S3 links expire and are personal; keep only the path part
                links = [re.sub(r"\?X-Amz-[^\t]*", "?<signed>", l) for l in links]
                name = slug(url)
                (out / f"{name}.txt").write_text(f"URL: {url}\nFINAL: {page.url}\n\n{text}", encoding="utf-8")
                (out / f"{name}.links.txt").write_text("\n".join(links), encoding="utf-8")
                print("saved a page" if QUIET else f"saved {name} ({len(text)} chars)")
            except Exception as e:  # keep going for the other pages
                print("FAILED a page" if QUIET else f"FAILED {url}: {e}")
        browser.close()


if __name__ == "__main__":
    main()
