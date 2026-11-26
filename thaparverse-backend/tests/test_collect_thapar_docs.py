import json

from scripts import collect_thapar_docs as collector

SAMPLE_HTML = """
<!doctype html>
<html>
  <head><title>TIET Academic Regulations</title></head>
  <body>
    <nav><a href="/home">Home</a></nav>
    <main>
      <h1>Academic Regulations 2026-27</h1>
      <p>
        Students must maintain at least 75 percent attendance across lectures,
        tutorials, and practicals in every registered course to remain eligible
        for end-semester examinations. Medical leave must be submitted to the
        Dean of Academic Affairs within seven working days of returning.
      </p>
      <a href="/uploads/Academic_Regulations_2026-27.pdf">Download Academic Regulations 2026-27</a>
      <a href="https://example.com/unrelated.pdf">External PDF</a>
      <a href="/students/hostel-rules">Hostel Rules &amp; Guidelines</a>
    </main>
    <footer>Copyright TIET</footer>
  </body>
</html>
"""

THIN_HUB_HTML = """
<!doctype html>
<html>
  <head><title>Downloads</title></head>
  <body>
    <main>
      <a href="/uploads/Fee_Structure_2026-27.pdf">Fee Structure 2026-27</a>
    </main>
  </body>
</html>
"""


class _AllowAllRobots:
    def can_fetch(self, _url: str) -> bool:
        return True


class _BlockHostelRobots:
    def can_fetch(self, url: str) -> bool:
        return "hostel" not in url


def test_domain_restriction_allows_only_thapar_edu():
    assert collector.is_allowed_url("https://www.thapar.edu/students") is True
    assert collector.is_allowed_url("https://cl.thapar.edu/rules.pdf") is True
    assert collector.is_allowed_url("https://thapar.edu/academics") is True
    assert collector.is_allowed_url("https://notthapar.edu/file.pdf") is False
    assert collector.is_allowed_url("https://example.com/thapar.edu/file.pdf") is False
    assert collector.is_allowed_url("ftp://www.thapar.edu/file.pdf") is False


def test_normalize_url_encodes_spaces_without_double_encoding():
    raw = (
        "https://www.thapar.edu/upload/files/"
        "FINAL LIST OF MERIT-CUM MEANS SCHOLARSHIP AWARDEE FOR 2022-23.pdf#page=1"
    )
    encoded = collector.normalize_url(raw)
    assert " " not in encoded
    assert encoded.endswith(
        "/FINAL%20LIST%20OF%20MERIT-CUM%20MEANS%20SCHOLARSHIP%20AWARDEE%20FOR%202022-23.pdf"
    )
    # Re-normalizing an already percent-encoded URL must not produce %2520.
    assert collector.normalize_url(encoded) == encoded


def test_metadata_inference_helpers():
    assert collector.infer_doc_type("Academic Regulations 2026-27", "https://thapar.edu") == (
        "regulation"
    )
    assert collector.infer_doc_type("Odd Sem Fee Structure", "https://thapar.edu") == (
        "fee_schedule"
    )
    assert collector.infer_doc_type("Academic Calendar 2026", "https://thapar.edu") == "calendar"
    assert collector.infer_department("Hostel Retention Notice", "https://thapar.edu") == (
        "Student Affairs"
    )
    assert collector.infer_department("Library Rules", "https://cl.thapar.edu/") == (
        "Central Library"
    )
    assert collector.infer_effective_date("Regulations 2026-27", "") == "2026-07-01"
    assert collector.infer_effective_date("Notice 2026-11-12", "") == "2026-11-12"


def test_extract_html_metadata_resolves_and_filters_external_links():
    meta = collector.extract_html_metadata(SAMPLE_HTML, "https://www.thapar.edu/academics")
    assert meta["title"] == "Academic Regulations 2026-27"
    assert meta["prose_length"] > 200
    assert meta["doc_links"] == [
        {
            "url": "https://www.thapar.edu/uploads/Academic_Regulations_2026-27.pdf",
            "label": "Download Academic Regulations 2026-27",
            "ext": ".pdf",
        }
    ]
    assert any(
        link["url"] == "https://www.thapar.edu/students/hostel-rules"
        for link in meta["page_links"]
    )


def test_merge_manifest_preserves_manual_entries_and_fills_missing_url():
    existing = [
        {
            "file": "Academic_Regulations_2026-27.pdf",
            "id": "manual-id",
            "title": "Hand-curated Title",
            "source_url": "",
        }
    ]
    incoming = [
        {
            "file": "Academic_Regulations_2026-27.pdf",
            "id": "auto-id",
            "title": "Auto Title",
            "source_url": "https://www.thapar.edu/uploads/Academic_Regulations_2026-27.pdf",
        },
        {
            "file": "Hostel_Rules.pdf",
            "id": "hostel-rules",
            "title": "Hostel Rules",
            "source_url": "https://www.thapar.edu/uploads/Hostel_Rules.pdf",
        },
    ]

    merged, added, updated_urls = collector.merge_manifest(existing, incoming)
    assert added == 1
    assert updated_urls == 1
    assert len(merged) == 2
    assert merged[0]["title"] == "Hand-curated Title"
    assert merged[0]["source_url"] == (
        "https://www.thapar.edu/uploads/Academic_Regulations_2026-27.pdf"
    )
    assert merged[1]["file"] == "Hostel_Rules.pdf"


def test_collect_documents_downloads_page_and_linked_pdfs_and_respects_robots(tmp_path):
    docs_dir = tmp_path / "documents"
    manifest_path = docs_dir / "manifest.json"
    fake_pages = {
        "https://www.thapar.edu/academics": (SAMPLE_HTML.encode("utf-8"), "text/html"),
        "https://www.thapar.edu/uploads/Academic_Regulations_2026-27.pdf": (
            b"%PDF-1.4 fake pdf bytes",
            "application/pdf",
        ),
        "https://www.thapar.edu/downloads": (THIN_HUB_HTML.encode("utf-8"), "text/html"),
        "https://www.thapar.edu/uploads/Fee_Structure_2026-27.pdf": (
            b"%PDF-1.4 fake fee pdf",
            "application/pdf",
        ),
    }

    collected = collector.collect_documents(
        seeds=[
            {"url": "https://www.thapar.edu/academics", "follow_pdfs": True},
            {"url": "https://www.thapar.edu/downloads", "follow_pdfs": True},
            {"url": "https://www.thapar.edu/hostel-private", "follow_pdfs": True},
            {"url": "https://example.com/outside.pdf", "follow_pdfs": True},
        ],
        docs_dir=docs_dir,
        manifest_path=manifest_path,
        delay=0.0,
        min_chars=150,
        fetcher=lambda u: fake_pages[u],
        robots=_BlockHostelRobots(),
    )

    saved_files = sorted(p.name for p in docs_dir.iterdir() if p.name != "manifest.json")
    # Thin hub page (/downloads) is skipped as HTML, while its linked Fee PDF is saved.
    assert saved_files == [
        "Academic_Regulations_2026-27.pdf",
        "Fee_Structure_2026-27.pdf",
        "www_academics.html",
    ]
    assert len(collected) == 3

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest) == 3
    assert all(entry["source_url"].startswith("https://www.thapar.edu/") for entry in manifest)


def test_collect_documents_dry_run_writes_nothing(tmp_path):
    docs_dir = tmp_path / "documents"
    manifest_path = docs_dir / "manifest.json"

    collected = collector.collect_documents(
        seeds=[{"url": "https://www.thapar.edu/academics", "follow_pdfs": True}],
        docs_dir=docs_dir,
        manifest_path=manifest_path,
        delay=0.0,
        min_chars=150,
        dry_run=True,
        fetcher=lambda _u: (SAMPLE_HTML.encode("utf-8"), "text/html"),
        robots=_AllowAllRobots(),
    )

    assert len(collected) == 2
    assert not docs_dir.exists()
    assert not manifest_path.exists()
