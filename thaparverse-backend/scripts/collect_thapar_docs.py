"""
scripts/collect_thapar_docs.py
------------------------------
Polite collector for official public pages and PDF/DOCX documents hosted on
thapar.edu (and *.thapar.edu subdomains).

WHY this exists:
    ThaparVerse's /ask accuracy is bounded by the official documents in
    data/documents/. Manually downloading PDFs and filling manifest.json
    (especially source_url and effective_date) is tedious. This script:
      1. Reads seed URLs from data/thapar_sources.json (or --url flags).
      2. Respects robots.txt and rate limits (--delay).
      3. Saves substantive HTML pages and linked official PDF/DOCX files into
         data/documents/.
      4. Safely registers new files in data/documents/manifest.json with real
         source_url links, inferred department/doc_type/date, and never
         overwrites manually edited manifest entries.

Usage (from thaparverse-backend/):
    # Preview what would be collected without writing files
    python scripts/collect_thapar_docs.py --dry-run

    # Collect pages + linked PDFs from data/thapar_sources.json
    python scripts/collect_thapar_docs.py

    # Collect from specific official URLs and immediately rebuild college_docs
    python scripts/collect_thapar_docs.py \\
        --url https://www.thapar.edu/students \\
        --match "regulation|hostel|scholarship|calendar|fee|exam|attendance|leave" \\
        --ingest

    # Only download PDF/DOCX files (skip saving HTML pages)
    python scripts/collect_thapar_docs.py --pdfs-only --max-total 30
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from pathlib import Path

from bs4 import BeautifulSoup

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from config import DATA_DIR, DOCUMENTS_DIR  # noqa: E402

MANIFEST_PATH = DOCUMENTS_DIR / "manifest.json"
DEFAULT_SOURCES_PATH = DATA_DIR / "thapar_sources.json"
USER_AGENT = "ThaparVerseAcademicCollector/0.1 (TIET UCS503P student project)"

ALLOWED_DOMAINS = ("thapar.edu",)
BINARY_EXTS = {".pdf", ".docx"}
HTML_EXTS = {".html", ".htm", ""}
MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MB safety cap per document

# Default keyword filter used when --discover-pages is enabled without --match.
DEFAULT_DISCOVER_REGEX = (
    r"regulation|hostel|scholarship|calendar|fee|exam|attendance|leave|"
    r"bonafide|elective|syllabus|scheme|library|placement|notice|circular|"
    r"policy|refund|ordinance|guideline|academic|grading|handbook"
)


def is_allowed_url(url: str) -> bool:
    """Allow only http(s) URLs on thapar.edu or *.thapar.edu subdomains."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").lower()
    return any(host == d or host.endswith(f".{d}") for d in ALLOWED_DOMAINS)


def normalize_url(url: str) -> str:
    """Strip fragments/control chars and percent-encode raw spaces in path/query.

    College websites frequently put unencoded spaces in PDF hrefs (e.g.
    "/upload/files/FINAL LIST ...pdf"). Browsers encode these silently, while
    Python's urllib rejects raw spaces as control characters. Keeping '%' in
    `safe` prevents double-encoding URLs that already contain '%20'.
    """
    cleaned = re.sub(r"[\r\n\t]+", "", url.strip())
    parsed = urllib.parse.urlparse(cleaned)
    safe_path = urllib.parse.quote(parsed.path, safe="/:@!$&'()*+,;=-._~%")
    safe_query = urllib.parse.quote(parsed.query, safe="=&/:@!$'()*+,;=-._~%")
    return urllib.parse.urlunparse(
        parsed._replace(path=safe_path, query=safe_query, fragment="")
    )


def slugify(text: str, max_len: int = 80) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (slug[:max_len].strip("-")) or "thapar-doc"


def safe_filename(url: str, ext: str) -> str:
    """Generate a filesystem-safe filename from a thapar.edu URL."""
    parsed = urllib.parse.urlparse(url)
    raw_name = urllib.parse.unquote(Path(parsed.path).name)
    if ext in BINARY_EXTS and raw_name:
        stem = Path(raw_name).stem
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
        if cleaned:
            return f"{cleaned[:90]}{ext}"

    host_prefix = (parsed.hostname or "thapar").split(".")[0]
    path_slug = slugify(parsed.path or "index", max_len=70)
    return f"{host_prefix}_{path_slug}{ext}"


def infer_doc_type(title: str, url: str, default: str = "document") -> str:
    blob = f"{title} {url}".lower()
    if any(k in blob for k in ("fee", "tuition", "charges", "mess_fee")):
        return "fee_schedule"
    if any(k in blob for k in ("calendar", "timetable", "date sheet", "datesheet")):
        return "calendar"
    if any(k in blob for k in ("regulation", "ordinance", "handbook", "scheme", "syllabus")):
        return "regulation"
    if any(k in blob for k in ("policy", "refund", "scholarship", "anti-ragging", "guideline")):
        return "policy"
    if any(k in blob for k in ("notice", "circular", "retention", "allotment", "schedule")):
        return "notice"
    return default


def infer_department(title: str, url: str, default: str = "") -> str:
    blob = f"{title} {url}".lower()
    rules = [
        (("csed", "computer science", "ai-ds", "ai & data science"), "CSED"),
        (("hostel", "warden", "mess", "dosa", "student affairs"), "Student Affairs"),
        (("fee", "accounts", "tuition", "challan"), "Accounts Section"),
        (("admission", "refund", "counselling"), "Admissions"),
        (("exam", "date sheet", "re-evaluation", "grading"), "Examination Section"),
        (("library", "cl.thapar.edu"), "Central Library"),
        (("placement", "cilp", "internship", "recruiter"), "CILP"),
        (("scholarship", "academic", "regulation", "calendar", "doaa"), "Dean of Academic Affairs"),
    ]
    for keywords, dept in rules:
        if any(k in blob for k in keywords):
            return dept
    return default


def infer_effective_date(title: str, url: str) -> str:
    """Infer YYYY-MM-DD when a clear date or academic year appears in title/URL."""
    blob = f"{title} {url}"
    iso = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", blob)
    if iso:
        return iso.group(1)

    # Academic year patterns like "2026-27", "2026-2027", or "26-27"
    ay_full = re.search(r"\b(20\d{2})\s*[-_/]\s*(?:20)?(\d{2})\b", blob)
    if ay_full:
        year = ay_full.group(1)
        return f"{year}-07-01"

    year_only = re.search(r"\b(202[3-9]|203\d)\b", blob)
    if year_only:
        return f"{year_only.group(1)}-07-01"
    return ""


def extract_html_metadata(html_text: str, page_url: str) -> dict:
    """Extract title, clean prose length, PDF/DOCX links, and same-domain HTML links."""
    soup = BeautifulSoup(html_text, "html.parser")

    title = ""
    h1 = soup.find("h1")
    if h1 and h1.get_text(strip=True):
        title = h1.get_text(" ", strip=True)
    elif soup.title and soup.title.get_text(strip=True):
        title = soup.title.get_text(" ", strip=True)
    title = re.sub(r"\s+", " ", title).strip()

    doc_links: list[dict] = []
    page_links: list[dict] = []
    seen_urls: set[str] = set()

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        resolved = normalize_url(urllib.parse.urljoin(page_url, href))
        if resolved in seen_urls or not is_allowed_url(resolved):
            continue
        seen_urls.add(resolved)

        label = re.sub(r"\s+", " ", anchor.get_text(" ", strip=True)).strip()
        ext = Path(urllib.parse.urlparse(resolved).path).suffix.lower()

        if ext in BINARY_EXTS:
            doc_links.append({"url": resolved, "label": label, "ext": ext})
        elif ext in HTML_EXTS:
            page_links.append({"url": resolved, "label": label})

    # Measure substantive prose length (matching rag/extract.py stripping).
    body_soup = BeautifulSoup(html_text, "html.parser")
    for tag in body_soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    prose = re.sub(r"\s+", " ", body_soup.get_text(" ", strip=True)).strip()

    return {
        "title": title,
        "prose_length": len(prose),
        "doc_links": doc_links,
        "page_links": page_links,
    }


class RobotsGuard:
    """Caches robots.txt rules per host so we politely respect disallow rules."""

    def __init__(self, user_agent: str = USER_AGENT, timeout: int = 10):
        self.user_agent = user_agent
        self.timeout = timeout
        self._parsers: dict[str, urllib.robotparser.RobotFileParser | None] = {}

    def can_fetch(self, url: str) -> bool:
        parsed = urllib.parse.urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._parsers:
            robots_url = f"{origin}/robots.txt"
            parser = urllib.robotparser.RobotFileParser()
            try:
                req = urllib.request.Request(robots_url, headers={"User-Agent": self.user_agent})
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    lines = resp.read().decode("utf-8", errors="replace").splitlines()
                parser.parse(lines)
                self._parsers[origin] = parser
            except urllib.error.HTTPError as exc:
                # 404 means no robots.txt published; other errors default to cautious allow=False.
                self._parsers[origin] = None if exc.code == 404 else parser
                if exc.code != 404:
                    parser.disallow_all = True
            except Exception:  # noqa: BLE001
                self._parsers[origin] = None

        cached = self._parsers[origin]
        return True if cached is None else cached.can_fetch(self.user_agent, url)


def fetch_url(url: str, timeout: int = 20) -> tuple[bytes, str]:
    """Download a URL and return (raw_bytes, content_type)."""
    req = urllib.request.Request(normalize_url(url), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        content_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        data = resp.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise ValueError(f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB cap")
        return data, content_type


def load_seed_sources(path: Path) -> list[dict]:
    """Load seed URLs from JSON (supports either a list or {'sources': [...]})."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw["sources"] if isinstance(raw, dict) else raw
    seeds: list[dict] = []
    for item in items:
        if isinstance(item, str):
            seeds.append({"url": item, "follow_pdfs": True})
        elif isinstance(item, dict) and item.get("url"):
            seeds.append({"follow_pdfs": True, **item})
    return seeds


def merge_manifest(
    existing: list[dict], new_entries: list[dict]
) -> tuple[list[dict], int, int]:
    """Safely merge manifest entries without clobbering manually curated records.

    Returns (merged_entries, added_count, updated_urls_count).
    """
    merged = [dict(e) for e in existing]
    by_file = {e.get("file"): i for i, e in enumerate(merged) if e.get("file")}
    seen_urls = {normalize_url(e["source_url"]) for e in merged if e.get("source_url")}

    added, updated_urls = 0, 0
    for entry in new_entries:
        fname = entry["file"]
        src_url = normalize_url(entry.get("source_url", ""))

        if fname in by_file:
            idx = by_file[fname]
            if not merged[idx].get("source_url") and src_url:
                merged[idx]["source_url"] = src_url
                seen_urls.add(src_url)
                updated_urls += 1
            continue

        if src_url and src_url in seen_urls:
            continue

        merged.append(entry)
        by_file[fname] = len(merged) - 1
        if src_url:
            seen_urls.add(src_url)
        added += 1

    return merged, added, updated_urls


def build_manifest_entry(
    filename: str,
    url: str,
    title: str,
    seed: dict,
) -> dict:
    clean_title = title.strip() or Path(filename).stem.replace("_", " ").replace("-", " ")
    clean_title = re.sub(r"^[\s•·\-–—]+", "", clean_title).strip()
    return {
        "file": filename,
        "id": slugify(Path(filename).stem),
        "title": clean_title,
        "doc_type": infer_doc_type(clean_title, url, default=seed.get("doc_type", "document")),
        "department": infer_department(clean_title, url, default=seed.get("department", "")),
        "effective_date": infer_effective_date(clean_title, url),
        "valid_until": "",
        "authority": seed.get("authority", ""),
        "source_url": normalize_url(url),
    }


def _detect_extension(url: str, content_type: str) -> str | None:
    ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
    if ext == ".pdf" or content_type == "application/pdf":
        return ".pdf"
    if ext == ".docx" or "wordprocessingml" in content_type:
        return ".docx"
    if ext in HTML_EXTS or content_type in {"text/html", "application/xhtml+xml", ""}:
        return ".html"
    return None


def collect_documents(
    seeds: list[dict],
    docs_dir: Path = DOCUMENTS_DIR,
    manifest_path: Path = MANIFEST_PATH,
    save_pages: bool = True,
    follow_pdfs: bool = True,
    discover_pages: bool = False,
    match_pattern: str | None = None,
    min_chars: int = 300,
    max_pdfs_per_page: int = 15,
    max_total: int = 40,
    delay: float = 1.5,
    overwrite: bool = False,
    dry_run: bool = False,
    fetcher=fetch_url,
    robots: RobotsGuard | None = None,
) -> list[dict]:
    """Collect official HTML pages and linked PDF/DOCX files into docs_dir."""
    robots = robots or RobotsGuard()
    match_re = re.compile(match_pattern, re.IGNORECASE) if match_pattern else None
    discover_re = re.compile(match_pattern or DEFAULT_DISCOVER_REGEX, re.IGNORECASE)

    existing_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else []
    )
    existing_urls = {
        normalize_url(e["source_url"]) for e in existing_manifest if e.get("source_url")
    }

    queue: list[tuple[dict, int]] = [(s, 0) for s in seeds]
    visited_pages: set[str] = set()
    queued_binaries: set[str] = set()
    collected_entries: list[dict] = []
    request_count = 0

    def _polite_fetch(target_url: str) -> tuple[bytes, str] | None:
        nonlocal request_count
        if not is_allowed_url(target_url):
            print(f"  ~ skipped off-domain URL: {target_url}")
            return None
        if not robots.can_fetch(target_url):
            print(f"  ~ disallowed by robots.txt: {target_url}")
            return None
        if request_count > 0 and delay > 0:
            time.sleep(delay)
        request_count += 1
        try:
            return fetcher(target_url)
        except Exception as exc:  # noqa: BLE001
            print(f"  ! failed to fetch {target_url}: {exc}")
            return None

    def _save_item(target_url: str, raw: bytes, ext: str, title: str, seed: dict) -> bool:
        filename = safe_filename(target_url, ext)
        dest = docs_dir / filename
        norm_url = normalize_url(target_url)

        if not overwrite and (dest.exists() or norm_url in existing_urls):
            print(f"  = already present: {filename}")
            return False

        entry = build_manifest_entry(filename, norm_url, title, seed)
        if dry_run:
            print(f"  [dry-run] would save {filename} <- {norm_url}")
        else:
            docs_dir.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            print(f"  + saved {filename} ({len(raw) // 1024} KB)")
        collected_entries.append(entry)
        existing_urls.add(norm_url)
        return True

    while queue and len(collected_entries) < max_total:
        seed, depth = queue.pop(0)
        url = normalize_url(seed["url"])
        if url in visited_pages:
            continue
        visited_pages.add(url)

        fetched = _polite_fetch(url)
        if fetched is None:
            continue
        raw, content_type = fetched
        ext = _detect_extension(url, content_type)
        if ext is None:
            print(f"  ~ unsupported content type ({content_type}) at {url}")
            continue

        if ext in BINARY_EXTS:
            _save_item(url, raw, ext, seed.get("title", ""), seed)
            continue

        # HTML page: parse metadata + links.
        html_text = raw.decode("utf-8", errors="replace")
        meta = extract_html_metadata(html_text, url)

        if save_pages and meta["prose_length"] >= min_chars:
            _save_item(url, raw, ".html", seed.get("title") or meta["title"], seed)
        elif save_pages:
            print(
                f"  ~ skipped thin HTML page ({meta['prose_length']} chars): {url}"
            )

        # Follow linked PDF/DOCX documents on this page.
        if follow_pdfs and seed.get("follow_pdfs", True):
            downloaded_here = 0
            for doc in meta["doc_links"]:
                if len(collected_entries) >= max_total or downloaded_here >= max_pdfs_per_page:
                    break
                doc_url = doc["url"]
                if doc_url in queued_binaries:
                    continue
                if match_re and not match_re.search(f"{doc['label']} {doc_url}"):
                    continue
                queued_binaries.add(doc_url)

                if not overwrite and doc_url in existing_urls:
                    print(f"  = already indexed URL: {doc_url}")
                    continue

                if dry_run:
                    fname = safe_filename(doc_url, doc["ext"])
                    print(f"  [dry-run] would save {fname} <- {doc_url}")
                    collected_entries.append(
                        build_manifest_entry(fname, doc_url, doc["label"], seed)
                    )
                    downloaded_here += 1
                    continue

                doc_fetched = _polite_fetch(doc_url)
                if doc_fetched is None:
                    continue
                doc_raw, doc_ct = doc_fetched
                doc_ext = _detect_extension(doc_url, doc_ct)
                if doc_ext in BINARY_EXTS:
                    if _save_item(doc_url, doc_raw, doc_ext, doc["label"], seed):
                        downloaded_here += 1

        # Optional 1-hop discovery of matching same-domain HTML pages.
        if discover_pages and depth == 0:
            for link in meta["page_links"]:
                if link["url"] in visited_pages:
                    continue
                if discover_re.search(f"{link['label']} {link['url']}"):
                    queue.append(({**seed, "url": link["url"], "title": link["label"]}, 1))

    if not dry_run and collected_entries:
        merged, added, updated_urls = merge_manifest(existing_manifest, collected_entries)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(merged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(
            f"\nManifest updated: +{added} new entries, {updated_urls} source_url(s) filled "
            f"(total: {len(merged)})."
        )
    elif dry_run:
        print(f"\n[dry-run] {len(collected_entries)} document(s) would be collected.")
    else:
        print("\nNo new documents collected.")

    return collected_entries


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect official public pages and PDF/DOCX documents from thapar.edu."
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=DEFAULT_SOURCES_PATH,
        help=f"Seed URL JSON file (default: {DEFAULT_SOURCES_PATH})",
    )
    parser.add_argument(
        "--url",
        action="append",
        dest="urls",
        default=[],
        help="Specific thapar.edu URL to collect (repeatable; overrides --sources)",
    )
    parser.add_argument(
        "--pdfs-only",
        action="store_true",
        help="Only download PDF/DOCX files; do not save HTML pages",
    )
    parser.add_argument(
        "--no-follow-pdfs",
        action="store_true",
        help="Do not download PDF/DOCX links found on HTML pages",
    )
    parser.add_argument(
        "--discover-pages",
        action="store_true",
        help="Follow 1 hop of matching thapar.edu subpages from seed URLs",
    )
    parser.add_argument(
        "--match",
        default=None,
        help="Regex filter for discovered PDF and subpage links",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=300,
        help="Minimum clean text characters required to save an HTML page",
    )
    parser.add_argument(
        "--max-pdfs-per-page",
        type=int,
        default=15,
        help="Maximum linked PDFs to download from any single page",
    )
    parser.add_argument(
        "--max-total",
        type=int,
        default=40,
        help="Maximum total files to collect in one run",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Seconds to wait between HTTP requests",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download files even if already present in data/documents/",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview what would be collected without writing files or manifest",
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Run ingest.py automatically after collecting new documents",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.urls:
        seeds = [{"url": u, "follow_pdfs": not args.no_follow_pdfs} for u in args.urls]
    else:
        if not args.sources.exists():
            print(f"Sources file not found: {args.sources}")
            return 1
        seeds = load_seed_sources(args.sources)

    collected = collect_documents(
        seeds=seeds,
        save_pages=not args.pdfs_only,
        follow_pdfs=not args.no_follow_pdfs,
        discover_pages=args.discover_pages,
        match_pattern=args.match,
        min_chars=args.min_chars,
        max_pdfs_per_page=args.max_pdfs_per_page,
        max_total=args.max_total,
        delay=args.delay,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )

    if args.ingest and not args.dry_run and collected:
        print("\nRebuilding college_docs index via ingest.py...")
        import ingest

        ingest.main()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
