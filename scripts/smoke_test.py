"""Smoke test: calls every endpoint of a RUNNING backend with the sample PDF.

Start the backend first (uvicorn backend.main:app --reload), then in another terminal:

    python scripts/smoke_test.py
    python scripts/smoke_test.py --base-url http://127.0.0.1:8000 --pdf sample_documents/acme_annual_report_sample.pdf
    python scripts/smoke_test.py --list-only      # after a restart: are the documents still there?

Needs only `requests`. Exit code 0 = everything passed, 1 = something failed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
failures: list[str] = []


def check(ok: bool, label: str, extra: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}{(' - ' + extra) if extra and not ok else ''}")
    if not ok:
        failures.append(label)


def is_detail_error(resp: requests.Response, status: int) -> bool:
    try:
        return resp.status_code == status and isinstance(resp.json().get("detail"), str)
    except ValueError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--pdf", default=str(ROOT / "sample_documents" / "acme_annual_report_sample.pdf"))
    parser.add_argument("--list-only", action="store_true", help="only list documents (use after a restart)")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    try:
        health = requests.get(f"{base}/health", timeout=10)
    except requests.exceptions.ConnectionError:
        print(f"Could not reach the backend at {base}.\nStart it first:  uvicorn backend.main:app --reload")
        return 1

    print("GET /health")
    providers = health.json().get("providers", {})
    check(health.status_code == 200 and health.json().get("status") == "ok", "status ok")
    print(f"       providers: {providers}")

    if args.list_only:
        print("GET /documents")
        docs = requests.get(f"{base}/documents", timeout=10).json()["documents"]
        for d in docs:
            print(f"       {d['document_id']}  {d['document_name']}  {d['pages']} pages  {d['uploaded_at']}")
        check(len(docs) > 0, "documents survived the restart")
        return 1 if failures else 0

    pdf = Path(args.pdf)
    if not pdf.is_file():
        print(f"PDF not found: {pdf}")
        return 1

    print("POST /upload")
    resp = requests.post(f"{base}/upload", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")}, timeout=300)
    check(resp.status_code == 200, "200 OK", resp.text[:200])
    up = resp.json()
    check(up.get("status") == "success" and up.get("pages") == 5, "5 pages, status success")
    check(up.get("counts", {}).get("tables") == 3 and up["counts"].get("images") == 1, "3 tables and 1 image found", str(up.get("counts")))
    print(f"       counts={up.get('counts')} warnings={up.get('warnings')}")
    doc_id = up["document_id"]

    print("GET /documents")
    docs = requests.get(f"{base}/documents", timeout=10).json()["documents"]
    check(any(d["document_id"] == doc_id for d in docs), "uploaded document is listed")

    print("POST /ask (table question)")
    ask = requests.post(f"{base}/ask", json={"question": "What was the net profit in 2023?"}, timeout=180).json()
    check(ask["found"] is True and "13,420" in ask["answer"], "answer contains 13,420")
    top = ask["sources"][0] if ask["sources"] else {}
    check(top.get("page_number") == 2 and top.get("content_type") == "table" and top.get("item_id") == "p2-t1", "source is page 2, table p2-t1")
    check(bool(top.get("table_markdown")) and top.get("image_url") is None, "table_markdown filled, image_url null")

    print("POST /ask (chart question)")
    chart = requests.post(f"{base}/ask", json={"question": "What was the customer satisfaction score in 2021?", "document_id": doc_id}, timeout=180).json()
    figures = [s for s in chart["sources"] if s["content_type"] in ("chart", "image")]
    check(chart["found"] and len(figures) > 0, "a chart/image source is returned", str(chart)[:200])
    if figures:
        url = figures[0]["image_url"]
        check(url.startswith("/files/images/"), "image_url is relative", url)
        print("GET /files/images/{image_id}")
        img = requests.get(base + url, timeout=10)
        check(img.status_code == 200 and img.content[:4] == b"\x89PNG", "image bytes are a PNG")

    print("POST /ask (not in the documents)")
    nf = requests.post(f"{base}/ask", json={"question": "How many moons does Jupiter have?"}, timeout=60).json()
    check(nf["found"] is False and nf["sources"] == [] and "couldn't find" in nf["answer"], "found=false, no sources")

    print("Error codes")
    check(is_detail_error(requests.post(f"{base}/upload", files={"file": ("a.txt", b"hello", "text/plain")}, timeout=10), 400), "400 non-PDF")
    check(is_detail_error(requests.post(f"{base}/upload", files={"file": ("a.pdf", b"not a pdf", "application/pdf")}, timeout=10), 400), "400 fake PDF header")
    check(is_detail_error(requests.post(f"{base}/upload", files={"file": ("a.pdf", b"", "application/pdf")}, timeout=10), 400), "400 empty file")
    check(is_detail_error(requests.post(f"{base}/ask", json={"question": "x", "document_id": "nope"}, timeout=10), 404), "404 unknown document")
    check(is_detail_error(requests.get(f"{base}/files/images/nope", timeout=10), 404), "404 unknown image")
    check(is_detail_error(requests.get(f"{base}/files/images/..%2Fmetadata.db", timeout=10), 404), "404 path traversal blocked")
    check(is_detail_error(requests.post(f"{base}/ask", json={"question": ""}, timeout=10), 422), "422 empty question")
    check(is_detail_error(requests.post(f"{base}/ask", json={"question": "x" * 2001}, timeout=10), 422), "422 question too long")

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED: {failures}")
        return 1
    print("All smoke checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
