"""The terminal chat reads PDFs itself (the same reader as the web chat), with only the standard library."""
from pathlib import Path

import pytest

from tlav import chat, pdf

FILES = Path(__file__).parent / "files"


@pytest.mark.parametrize("name", ["rc4-40.pdf", "rc4-128.pdf", "aes-128.pdf", "aes-256.pdf",
                                  "filter-first.pdf", "filter-first-rc4.pdf"])        # (the filter's own /Length comes first)
def test_pdfs_that_open_without_a_password_are_read(name):
    text = pdf.pdf_text((FILES / name).read_bytes())
    assert "Registration number: 12215873" in text and "Document — Lovely" in text


def test_every_page_of_a_long_pdf_is_read():
    text = pdf.pdf_text((FILES / "multipage.pdf").read_bytes())      # lengths given as "/Length 18 0 R"
    assert "Paragraph 0:" in text and "Paragraph 149:" in text and "The vault code is 7781-ZETA." in text
    assert "café" in text and "“quotes”" in text and "€" in text and text.count("\f") >= 10


def test_a_pdf_that_needs_a_password_is_refused_plainly():
    with pytest.raises(pdf.Locked):
        pdf.pdf_text((FILES / "locked.pdf").read_bytes())
    got, why = chat.read_attachment(str(FILES / "locked.pdf"), False)
    assert got is None and "password-protected" in why


def test_slash_file_takes_a_pdf(tmp_path):
    got, why = chat.read_attachment(str(FILES / "multipage.pdf"), False)
    assert why == "" and got["name"] == "multipage.pdf" and "7781-ZETA" in got["text"] and not got["cut"]


def test_a_pdf_with_no_text_says_so(tmp_path):
    scan = tmp_path / "scan.pdf"
    scan.write_bytes(b"%PDF-1.4\n1 0 obj\n<</Type/Catalog/Pages 2 0 R>>\nendobj\n2 0 obj\n<</Type/Pages/Kids[3 0 R]/Count 1>>\n"
                     b"endobj\n3 0 obj\n<</Type/Page/Parent 2 0 R/Contents 4 0 R>>\nendobj\n4 0 obj\n<</Length 9>>\nstream\n"
                     b"q 1 0 0 Q\nendstream\nendobj\ntrailer\n<</Root 1 0 R>>\n%%EOF\n")
    got, why = chat.read_attachment(str(scan), True)
    assert got is None and "no text inside" in why and "screenshot" in why
    _, why = chat.read_attachment(str(tmp_path / "x.pdf"), False)
    assert "No file" in why
    junk = tmp_path / "junk.pdf"
    junk.write_bytes(b"not a pdf at all")
    got, why = chat.read_attachment(str(junk), False)
    assert got is None and "couldn't be read" in why


def test_aes_matches_the_standard_test_vectors():
    # FIPS-197 appendix C
    key128, key256 = bytes(range(16)), bytes(range(32))
    plain = bytes.fromhex("00112233445566778899aabbccddeeff")
    c128 = pdf.aes_cbc_encrypt(key128, bytes(16), plain)
    c256 = pdf.aes_cbc_encrypt(key256, bytes(16), plain)
    assert c128.hex() == "69c4e0d86a7b0430d8cdb78070b4c55a"
    assert c256.hex() == "8ea2b7ca516745bfeafc49904b496089"
    assert pdf.aes_cbc_decrypt(key128, bytes(16), c128) == plain == pdf.aes_cbc_decrypt(key256, bytes(16), c256)
