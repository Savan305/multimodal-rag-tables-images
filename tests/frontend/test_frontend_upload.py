from frontend.components.upload import validate_pdf


def test_valid_pdf_header():
    assert validate_pdf("sample.pdf", b"%PDF-1.7\nbody", 1) is None


def test_reject_extension():
    assert "Only PDF" in validate_pdf("sample.txt", b"%PDF-1.7", 1)


def test_reject_empty():
    assert "empty" in validate_pdf("sample.pdf", b"", 1)


def test_reject_invalid_header():
    assert "header" in validate_pdf("sample.pdf", b"not a pdf", 1)


def test_reject_oversize():
    assert "maximum" in validate_pdf("sample.pdf", b"%PDF" + b"x" * 1024, 0.0001)
