"""Ready workflows to start from. Only the folders must still be picked."""

from typing import List


def v(step: str, value: str) -> dict:
    return {"step": step, "value": value}


def step(i: int, kind: str, x: int, y: int, set_: dict, title: str = "", checks: list = ()) -> dict:
    return {"id": f"s{i}", "kind": kind, "x": x, "y": y, "set": set_, "title": title, "checks": list(checks)}


def wires(*ws) -> List[dict]:
    return [{"from": f"s{w[0]}", "to": f"s{w[1]}", "way": w[2] if len(w) > 2 else ""} for w in ws]


ALL = {
    "downloads": {
        "name": "Tidy my Downloads", "about": "Sorts new files into folders", "icon": "folder", "group": "Files",
        "steps": [step(1, "new_file", 40, 130, {"folder": "", "types": ""}),
                  step(2, "ways", 320, 130, {"a": v("s1", "kind"), "words": ["Picture", "Document", "Music", "Video", "Archive"]}, "What kind of file?"),
                  *[step(3 + n, "move", x, y, {"file": v("s1", "file"), "how": "move", "folder": "", "sub": sub}, f"Into {sub}")
                    for n, (sub, x, y) in enumerate((("Pictures", 700, 0), ("Documents", 700, 200), ("Music", 700, 400), ("Videos", 390, 460), ("Archives", 70, 460)))]],
        "wires": wires((1, 2), (2, 3, "Picture"), (2, 4, "Document"), (2, 5, "Music"), (2, 6, "Video"), (2, 7, "Archive"))},
    "bills": {
        "name": "Bills into my table", "about": "Who, when and how much", "icon": "read", "group": "AI",
        "steps": [step(1, "new_file", 40, 140, {"folder": "", "types": "pdf, docx, txt"}, "New bill"),
                  step(2, "facts", 310, 80, {"source": v("s1", "file"), "facts": [{"name": "From", "what": "text", "hint": "who sent the bill"}, {"name": "Date", "what": "date", "hint": "the date of the bill"},
                                                                               {"name": "Amount", "what": "number", "hint": "the total to pay"}]}, "AI reads the bill"),
                  step(3, "if", 720, 100, {"a": v("s2", "Amount"), "how": "over", "b": "100"}, "Over 100?"),
                  step(4, "ask", 730, 420, {"text": [v("s2", "From"), ", ", v("s2", "Amount"), ". Shall I add it to your table?"]}),
                  step(5, "row", 290, 500, {"table": "", "columns": [{"name": "From", "value": v("s2", "From")}, {"name": "Date", "value": v("s2", "Date")}, {"name": "Amount", "value": v("s2", "Amount")},
                                                                    {"name": "File", "value": v("s1", "name")}]}, "Add to my table")],
        "wires": wires((1, 2), (2, 3), (3, 4, "yes"), (4, 5, "yes"), (3, 5, "no"))},
    "page": {
        "name": "Tell me when a page changes", "about": "A price, a timetable, a job page", "icon": "eye", "group": "Web",
        "steps": [step(1, "page_changed", 40, 140, {"url": "", "n": 60, "part": ""}),
                  step(2, "summary", 340, 140, {"source": v("s1", "new"), "size": "short", "lang": ""}, "What is new?"),
                  step(3, "write", 660, 140, {"folder": "", "name": "changes.txt", "how": "add", "text": [v("s1", "title"), "\n", v("s2", "text"), "\n", v("s1", "url"), "\n"]}, "Note it down")],
        "wires": wires((1, 2), (2, 3))},
    "receipt": {
        "name": "Photo of a receipt", "about": "Every item goes into my table", "icon": "look", "group": "See and hear",
        "steps": [step(1, "new_file", 40, 90, {"folder": "", "types": "jpg, jpeg, png, heic, pdf"}, "A photo or scan"),
                  step(2, "rows", 310, 60, {"source": v("s1", "file"), "what": "item on the receipt", "columns": [{"name": "Item", "what": "text", "hint": ""}, {"name": "Price", "what": "number", "hint": "what it cost"}]}, "AI lists the items"),
                  step(3, "each", 840, 90, {"list": v("s2", "rows"), "most": "100"}),
                  step(4, "row", 840, 380, {"table": "", "columns": [{"name": "Item", "value": dict(v("s3", "item"), key="Item")}, {"name": "Price", "value": dict(v("s3", "item"), key="Price")}, {"name": "Photo", "value": v("s1", "name")}]}, "Into my table")],
        "wires": wires((1, 2), (2, 3), (3, 4, "each"))},
    "memo": {
        "name": "Voice memo to notes", "about": "Speak, and find it written down", "icon": "ear", "group": "See and hear",
        "steps": [step(1, "new_file", 40, 120, {"folder": "", "types": "m4a, mp3, ogg, opus, wav, webm"}, "A new recording"),
                  step(2, "listen", 310, 100, {"file": v("s1", "file"), "times": "no"}, "Listen to it"),
                  step(3, "summary", 790, 120, {"source": v("s2", "text"), "size": "line", "lang": ""}, "In one sentence"),
                  step(4, "write", 790, 400, {"folder": "", "name": "voice notes.txt", "how": "add", "text": [v("s1", "name"), "\n", v("s3", "text"), "\n\n", v("s2", "text"), "\n\n"]}, "Into my notes")],
        "wires": wires((1, 2), (2, 3), (3, 4))},
    "documents": {
        "name": "Ask my documents", "about": "The answer, and where it stands", "icon": "books", "group": "AI",
        "steps": [step(1, "button", 40, 130, {"ask": "What do you want to know?"}, "My question"),
                  step(2, "docs", 350, 110, {"question": v("s1", "answer"), "folder": ""}, "Look in my documents")],
        "wires": wires((1, 2))},
    "letter": {
        "name": "A letter I can't read", "about": "Translated, and read aloud", "icon": "talk", "group": "AI",
        "steps": [step(1, "new_file", 40, 130, {"folder": "", "types": "pdf, docx, txt, jpg, png"}, "A letter"),
                  step(2, "translate", 310, 130, {"source": v("s1", "file"), "lang": "English"}),
                  step(3, "speak", 690, 120, {"text": v("s2", "text"), "folder": "", "name": ""}, "Read it to me")],
        "wires": wires((1, 2), (2, 3))},
    "morning": {
        "name": "My morning question", "about": "Looked up on the web, with the page", "icon": "clock", "group": "Web",
        "steps": [step(1, "clock", 40, 130, {"how": "day", "at": "07:00", "late": "run"}),
                  step(2, "look_up", 360, 110, {"question": "What is the weather like in London today?", "search": "weather London today"}, "Look it up"),
                  step(3, "write", 740, 120, {"folder": "", "name": "morning.txt", "how": "add", "text": [v("s1", "day"), ": ", v("s2", "text"), " (", v("s2", "url"), ")\n"]}, "Note it down")],
        "wires": wires((1, 2), (2, 3, "found"))},
}


def cards() -> List[dict]:
    return [{"id": k, "name": e["name"], "about": e["about"], "icon": e["icon"], "group": e["group"]} for k, e in ALL.items()]


def make(name: str) -> dict:
    e = ALL.get(name)
    if not e:
        raise ValueError("There's no example with that name.")
    return {"name": e["name"], "steps": e["steps"], "wires": e["wires"]}
