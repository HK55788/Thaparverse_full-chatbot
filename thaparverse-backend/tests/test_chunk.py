from rag.chunk import _heading, chunk_pages


def test_numbered_heading_is_detected_but_bibliography_is_not():
    assert _heading("4.2 Elective Change") == "4.2 Elective Change"
    assert _heading("4 Pandey, I. M., Financial Management, Pearson, 2015") is None


def test_chunking_preserves_page_and_section_metadata():
    pages = [{
        "page": 3,
        "text": "ACADEMIC REGULATIONS\n" + " ".join(["attendance"] * 30),
    }]

    chunks = chunk_pages(pages)

    assert len(chunks) == 1
    assert chunks[0]["section"] == "ACADEMIC REGULATIONS"
    assert chunks[0]["page"] == 3
    assert "attendance" in chunks[0]["text"]
