from rag.extract import _clean, _strip_repeating_lines


def test_clean_removes_page_numbers_and_rejoins_hyphenated_words():
    cleaned = _clean("regis-\ntration\nPage 2 of 4\n\n\nattendance")

    assert cleaned == "registration\n\nattendance"


def test_repeating_headers_are_removed():
    pages = [
        {"page": 1, "text": "Thapar Institute\nfirst page"},
        {"page": 2, "text": "Thapar Institute\nsecond page"},
        {"page": 3, "text": "Thapar Institute\nthird page"},
        {"page": 4, "text": "Thapar Institute\nfourth page"},
    ]

    cleaned = _strip_repeating_lines(pages)

    assert all("Thapar Institute" not in page["text"] for page in cleaned)
    assert cleaned[0]["text"] == "first page"
