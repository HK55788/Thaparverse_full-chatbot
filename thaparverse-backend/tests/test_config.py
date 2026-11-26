from config import CONTACTS_PATH, DATA_DIR, DB_PATH, DOCUMENTS_DIR


def test_runtime_paths_are_absolute_and_exist():
    assert DATA_DIR.is_absolute()
    assert DOCUMENTS_DIR.is_absolute()
    assert CONTACTS_PATH.is_absolute()
    assert DB_PATH.is_absolute()
    assert DOCUMENTS_DIR.exists()
    assert CONTACTS_PATH.exists()
