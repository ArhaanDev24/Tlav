"""Files people give the chat: reading them in the terminal, compressing long ones to what matters,
and saying plainly when a file is too big for the model."""
from pathlib import Path

from tlav import chat

FILES = Path(__file__).parent / "files"


def test_office_files_and_web_pages_are_read_in_the_terminal(tmp_path):
    got, _ = chat.read_attachment(str(FILES / "plan.docx"), False)
    assert "budget is 18,400 euros" in got["text"] and "Design | Asha | 3 Feb" in got["text"].replace("  ", " ")
    got, _ = chat.read_attachment(str(FILES / "review.pptx"), False)
    assert "Slide 2" in got["text"] and "Hire two engineers" in got["text"]
    got, _ = chat.read_attachment(str(FILES / "sales.xlsx"), False)
    assert "Sheet: Sales" in got["text"] and "South, 98, 143.5" in got["text"] and "Sheet: Notes" in got["text"]
    page = tmp_path / "page.html"
    page.write_text("<html><script>var x=1</script><h1>Lemon cake</h1><p>Bake at 180 &deg;C.</p></html>")
    got, _ = chat.read_attachment(str(page), False)
    assert "Lemon cake" in got["text"] and "180 °C" in got["text"] and "<" not in got["text"] and "var x" not in got["text"]


def test_text_in_any_common_encoding_is_read(tmp_path):
    (tmp_path / "u16.txt").write_text("the secret word is pineapple", encoding="utf-16")
    (tmp_path / "win.txt").write_bytes("crème brûlée costs 6 €".encode("cp1252"))
    (tmp_path / "bom.txt").write_text("Grüße", encoding="utf-8-sig")
    assert chat.read_attachment(str(tmp_path / "u16.txt"), False)[0]["text"] == "the secret word is pineapple"
    assert chat.read_attachment(str(tmp_path / "win.txt"), False)[0]["text"] == "crème brûlée costs 6 €"
    assert chat.read_attachment(str(tmp_path / "bom.txt"), False)[0]["text"] == "Grüße"
    got, why = chat.read_attachment(str(FILES / "locked.pdf"), False)
    assert got is None and "password-protected" in why


def test_a_long_file_keeps_the_part_that_answers_the_question():
    filler = "".join(f"Section {i}. The committee reviewed routine matters about parking.\n\n" for i in range(3000))
    text = filler + "Budget decision: the board approved 18,400 euros for the Lisbon office.\n\n" + filler
    out, kept = chat.squeeze(text, "How much was approved for Lisbon?", 4000)
    assert "18,400 euros" in out and len(out) <= 4200 and "[…]" in out and kept < 0.05
    summary, _ = chat.squeeze(text, "", 4000)
    nums = [int(n) for n in __import__("re").findall(r"Section (\d+)\.", summary)]
    assert nums[0] == 0 and max(nums) > 2500 and any(1000 < n < 2000 for n in nums)    # start, middle and end
    pages = "".join(f"ACME Confidential\nReal content on page {p}.\n{p} / 5\n\f" for p in range(1, 6))
    assert chat.tidy(pages).count("ACME Confidential") == 1 and "Real content on page 3." in chat.tidy(pages)


def test_files_are_compressed_to_the_room_the_model_has_and_too_big_files_are_named(monkeypatch, capsys):
    monkeypatch.setattr(chat, "chars_per_token", lambda url, text: 1.5)        # numbers and IDs: dense
    c = chat.Chat("http://x", {"model": "Qwen3.5 2B", "ctx": 4096})
    rows = "".join(f"Reg {10**8 + i}, roll K{1000 + i}, CGPA {5 + i % 50 / 10:.1f}\n" for i in range(4000))
    out = c._fit_files([{"name": "records.csv", "text": rows}], "highest CGPA")
    assert len(out[0]["text"]) / 1.5 < 4096 and out[0]["text"].startswith("[Tlav compressed this file")
    said = capsys.readouterr().out
    assert "too big for Qwen3.5 2B" in said and "tlav setup" in said
    small = c._fit_files([{"name": "note.txt", "text": "short note"}], "summary")
    assert small[0]["text"] == "short note" and capsys.readouterr().out == ""


def test_numbers_ids_and_dates_are_searchable_like_words():
    assert chat._terms("CGPA of 9.99 on 01-01-2003, ref TXN-001") == ["cgpa", "9.99", "01-01-2003", "ref", "txn-001"]
    rows = "".join(f"Reg 1{10000000 + i * 7} roll K{1000 + i} CGPA {5 + (i % 48) / 10:.2f}\n" + ("\n" if i % 30 == 29 else "")
                   for i in range(4000))
    rows += "\nReg 12299999 roll K7777A77 CGPA 9.99\n\n" + rows
    out, _ = chat.squeeze(rows, "Which student has a CGPA of 9.99?", 6000)
    assert "12299999" in out


def test_a_table_keeps_its_column_names_in_front_of_rows_from_far_down():
    doc = ""
    for pg in range(40):
        doc += f"Export batch {pg}\nReg. No\nRoll\nCGPA\n"
        for r in range(30):
            doc += f"{100000 + pg * 100 + r}\nK{pg}A{r}\n{'9.99' if (pg, r) == (33, 7) else '6.' + str(r % 9)}\n"
        doc += "\f"
    text, _ = chat.squeeze(doc, "Which student has a CGPA of 9.99?", 3000)
    assert "103307 | K33A7 | 9.99" in text and "(columns: Reg. No | Roll | CGPA)" in text
