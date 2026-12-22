"""Math that models write in LaTeX ($\\sin 30^\\circ = \\frac{1}{2}$) as plain readable text for the
terminal (sin 30° = 1/2). The web chat has the same rules in JavaScript, drawing fractions stacked."""

import re
from typing import List, Tuple

SYMBOLS = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε", "zeta": "ζ",
    "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν",
    "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "upsilon": "υ", "phi": "φ", "varphi": "φ",
    "chi": "χ", "psi": "ψ", "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ",
    "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
    "times": "×", "cdot": "·", "div": "÷", "pm": "±", "mp": "∓", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥",
    "neq": "≠", "ne": "≠", "approx": "≈", "equiv": "≡", "sim": "∼", "propto": "∝", "infty": "∞",
    "to": "→", "rightarrow": "→", "leftarrow": "←", "Rightarrow": "⇒", "Leftarrow": "⇐", "leftrightarrow": "↔",
    "Leftrightarrow": "⇔", "implies": "⇒", "iff": "⇔", "mapsto": "↦",
    "sum": "∑", "prod": "∏", "int": "∫", "oint": "∮", "partial": "∂", "nabla": "∇", "forall": "∀",
    "exists": "∃", "in": "∈", "notin": "∉", "subset": "⊂", "subseteq": "⊆", "supset": "⊃", "cup": "∪",
    "cap": "∩", "emptyset": "∅", "varnothing": "∅", "angle": "∠", "perp": "⊥", "parallel": "∥", "circ": "∘",
    "degree": "°", "ldots": "…", "cdots": "⋯", "dots": "…", "therefore": "∴", "because": "∵", "neg": "¬",
    "land": "∧", "lor": "∨", "wedge": "∧", "vee": "∨", "star": "⋆", "ast": "∗", "prime": "′", "hbar": "ħ",
    "ell": "ℓ", "Re": "ℜ", "Im": "ℑ", "aleph": "ℵ", "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉",
    "langle": "⟨", "rangle": "⟩", "mid": "∣", "vert": "|", "lbrace": "{", "rbrace": "}",
    "quad": "  ", "qquad": "    ", ",": " ", ";": " ", ":": " ", "!": "", " ": " ",
    "{": "{", "}": "}", "%": "%", "$": "$", "&": "&", "#": "#", "_": "_", "\\": "\n",
}
# written as words, upright (sin, log...)
FUNCTIONS = {"sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
             "log", "ln", "lg", "exp", "lim", "max", "min", "sup", "inf", "det", "gcd", "deg", "dim", "mod", "arg"}
DROP = {"left", "right", "big", "Big", "bigg", "Bigg", "displaystyle", "textstyle", "limits", "nolimits"}
WORDS = {"text", "mathrm", "mathbf", "mathit", "mathsf", "mathtt", "textbf", "textit", "operatorname", "mathbb",
         "mathcal", "boldsymbol", "bm", "rm", "bf", "it"}

SUP = dict(zip("0123456789+-=()niax", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱᵃˣ"))
SUB = dict(zip("0123456789+-=()aeoxijn", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓᵢⱼₙ"))
FRACTIONS = {("1", "2"): "½", ("1", "3"): "⅓", ("2", "3"): "⅔", ("1", "4"): "¼", ("3", "4"): "¾",
             ("1", "5"): "⅕", ("1", "6"): "⅙", ("1", "8"): "⅛"}


def _group(s: str, i: int) -> Tuple[str, int]:
    """The argument starting at s[i]: a {braced group} or one character/command. Returns (raw, next i)."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s):
        return "", i
    if s[i] == "{":
        depth, j = 0, i
        while j < len(s):
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    return s[i + 1:j], j + 1
            j += 1
        return s[i + 1:], len(s)
    if s[i] == "\\":
        m = re.match(r"\\([A-Za-z]+|.|$)", s[i:], re.S)
        return m.group(0), i + len(m.group(0))
    return s[i], i + 1


def _script(text: str, table: dict, mark: str) -> str:
    if text and all(ch in table for ch in text):
        return "".join(table[ch] for ch in text)
    return mark + (text if len(text) == 1 else "(" + text + ")")


def _wrap(t: str) -> str:
    """Parentheses around a fraction part that isn't a single number or symbol."""
    return t if re.fullmatch(r"[\w.′°π√∞]+", t) else "(" + t + ")"


def to_text(tex: str) -> str:
    """LaTeX math -> readable text."""
    out: List[str] = []
    i, s = 0, tex
    while i < len(s):
        ch = s[i]
        if ch == "\\":
            m = re.match(r"\\([A-Za-z]+|.|$)", s[i:], re.S)     # a backslash can end a line
            name, i = m.group(1), i + len(m.group(0))
            if name in ("frac", "dfrac", "tfrac", "cfrac"):
                a, i = _group(s, i)
                b, i = _group(s, i)
                a, b = to_text(a), to_text(b)
                out.append(FRACTIONS.get((a, b)) or f"{_wrap(a)}/{_wrap(b)}")
            elif name == "sqrt":
                n = ""
                if i < len(s) and s[i] == "[":
                    j = s.find("]", i)
                    if j < 0:                       # never closed: everything left belongs to it (no endless loop)
                        j = len(s)
                    n, i = s[i + 1:j], j + 1
                a, i = _group(s, i)
                a = to_text(a)
                root = {"": "√", "2": "√", "3": "∛", "4": "∜"}.get(n) or \
                    ("".join(SUP[c] for c in n) if all(c in SUP for c in n) else f"({to_text(n)})") + "√"
                out.append(root + (a if re.fullmatch(r"[\w.]+", a) else "(" + a + ")"))
            elif name in WORDS:
                a, i = _group(s, i)
                out.append(to_text(a) if name not in ("text", "textbf", "textit") else a)
            elif name in FUNCTIONS:
                out.append(name + ("" if i < len(s) and s[i] in "({[^_" else " "))
            elif name in ("vec", "hat", "bar", "overline", "dot", "tilde", "underline"):
                a, i = _group(s, i)
                out.append(to_text(a) + {"vec": "⃗", "hat": "̂", "bar": "̄", "overline": "̄", "dot": "̇",
                                          "tilde": "̃", "underline": ""}[name])
            elif name in ("boxed", "fbox"):              # maths models box the final answer
                a, i = _group(s, i)
                out.append(to_text(a))
            elif name in ("binom", "choose"):
                a, i = _group(s, i)
                b, i = _group(s, i)
                out.append(f"C({to_text(a)}, {to_text(b)})")
            elif name in DROP:
                pass
            elif name in SYMBOLS:
                out.append(SYMBOLS[name])
            elif name in ("begin", "end"):
                _, i = _group(s, i)
            else:
                out.append(name)
            continue
        if ch in "^_":
            a, i = _group(s, i + 1)
            if ch == "^" and a in ("\\circ", "\\degree", "o"):
                out.append("°")
                continue
            if ch == "^" and a in ("\\prime", "'"):
                out.append("′")
                continue
            out.append(_script(to_text(a), SUP if ch == "^" else SUB, ch))
            continue
        if ch in "{}":
            i += 1
            continue
        if ch == "&":                     # alignment in tables/aligned equations
            out.append(" ")
            i += 1
            continue
        if ch == "-":
            out.append("−")               # a real minus sign
            i += 1
            continue
        out.append(ch)
        i += 1
    text = "".join(out)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return re.sub(r" ([,.;:)\]°′])", r"\1", text).strip()


# $$...$$, \[...\], \(...\), and $...$ (not money: no space just inside the dollars, and it looks like math)
MATH = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)|(?<![\\$\w])\$(?![\s$])([^$\n]{1,400}?)(?<![\s\\])\$(?![\w$])",
                  re.S)


def looks_like_math(s: str) -> bool:
    return bool(re.search(r"\\[A-Za-z]|[\^_=]|^[A-Za-z]$|^[A-Za-z0-9]+[+\-*/][A-Za-z0-9]+$|^-?\d+\.\d+$", s))


def render(text: str) -> str:
    """Every math part of a message turned into readable text; everything else unchanged."""
    def one(m):
        body = next(g for g in m.groups() if g is not None)
        if m.group(4) is not None and not looks_like_math(body):
            return m.group(0)                       # $5 and $10: money, not math
        return to_text(body)
    return MATH.sub(one, text)


class Stream:
    """Math for text that arrives piece by piece (the terminal writes the answer as it comes): a part
    that may be math is held back until it closes, then given out converted; the rest goes straight on."""

    OPENERS = ("$$", "\\[", "\\(", "$")

    def __init__(self):
        self.buf = ""
        self.code = False            # inside a ``` block: "$HOME/$USER" is code, not maths
        self.ticks = ""              # back ticks at the very end: maybe the start of a fence

    def _open_at(self) -> int:
        spots = [self.buf.find(o) for o in self.OPENERS]
        spots = [s for s in spots if s >= 0]
        return min(spots) if spots else -1

    def _hopeless(self) -> bool:
        """This opener can't be math any more (it's money, or it never closed)."""
        b = self.buf
        if b.startswith("$$") or b.startswith("\\["):
            return len(b) > 3000
        if b.startswith("\\("):
            return len(b) > 600
        return len(b) > 1 and (b[1].isspace() or "\n" in b or len(b) > 420)

    def feed(self, text: str) -> str:
        """The same, with everything inside ``` fences passed on untouched."""
        text = self.ticks + text
        cut = len(text) - len(text.rstrip("`"))
        self.ticks = text[len(text) - cut:] if 0 < cut < 3 else ""
        text = text[:len(text) - len(self.ticks)]
        out = []
        for i, part in enumerate(text.split("```")):
            if i:
                if not self.code:
                    out.append(render(self.buf))
                    self.buf = ""
                out.append("```")
                self.code = not self.code
            out.append(part if self.code else self._feed(part))
        return "".join(out)

    def _feed(self, text: str) -> str:
        self.buf += text
        out = []
        while True:
            i = self._open_at()
            if i < 0:
                # a "\" or "$" at the very end may be the start of "\[", "\(" or "$$": wait for the next piece
                keep = 1 if self.buf.endswith(("\\", "$")) else 0
                out.append(self.buf[:len(self.buf) - keep])
                self.buf = self.buf[len(self.buf) - keep:]
                break
            out.append(self.buf[:i])
            self.buf = self.buf[i:]
            m = MATH.match(self.buf)
            if m and (m.end() < len(self.buf) or not self.buf.startswith("$") or self.buf.startswith("$$")):
                out.append(render(m.group(0)))     # (a single $..$ at the very end may still grow: wait)
                self.buf = self.buf[m.end():]
                continue
            if self._hopeless():
                out.append(self.buf[0])
                self.buf = self.buf[1:]
                continue
            break
        return "".join(out)

    def flush(self) -> str:
        out, self.buf, self.ticks = render(self.buf) + self.ticks, "", ""
        return out
