"""/tlav: Tlav's own skill. It looks at what is asked and does the work a model can't do alone.

- facts (who, when, where...): looked up on the web, with links, after a yes. Never a question about the person.
- sums and word problems: worked out three times, and the answers compared.
- anything else: answered, with what it isn't sure of said.

Measured before it was built, on small models. Reading web pages: facts right in 37 of 50 questions instead of 10
(Qwen2.5 1.5B). Three tries at a word problem: right in 20 of 22 cases when all agreed, in 0 of 10 when all differed.
Tried and left out, because they changed nothing: correcting wrong sums while the model writes (56% before and after),
and asking it to think step by step (43 of 60 against 45).
tests/ways.json has the examples of what goes where; the web chat has the same rules.
"""
import re
from typing import List, Optional

NUMBER = re.compile(r"(?<![\w.])[$€£₹]?\d[\d,]*(?:\.\d+)?%?|\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
                    r"fifteen|twenty|thirty|forty|fifty|sixty|hundred|thousand|half|third|quarter|twice|double|triple|dozen|percent)\b", re.I)
PERSONAL = re.compile(r"\b(?:i|i'm|i've|i'd|my|me|mine|myself|we|we're|our|ours|us)\b", re.I)
LOOKUP = re.compile(r"^(?:(?:do you know|tell me|can you tell me),? )?(?:in |on |at |by |from |to |of )?(?:who|whose|whom|when|where|which|"
                    r"what(?:'s| is| was| are| were| year| country| city| day| name| language| film| book| company)|"
                    r"how (?:old|tall|far|big|high|long|many|much|deep|heavy|fast) (?:is|was|are|were|did|does|do|people))\b", re.I)
ASKS_HOW_MUCH = re.compile(r"\bhow (?:much|many|long|far|old|fast)\b|\b(?:total|average|remain\w*|left|altogether|in all|percent\w*|"
                           r"cost|profit|sum|difference|calculate|compute|solve|per)\b|%|=", re.I)
EXPRESSION = re.compile(r"\d\s*[-+*/×÷^]\s*\(?\s*\d")

STEPS = "\n\nWork through it step by step. End with one line: Answer: <the answer>"
TRIES = 3


def way(question: str, files: bool = False) -> str:
    """'web', 'sums' or 'steps' (the plain way)."""
    q = " ".join(question.split())
    if files or "```" in question or len(q) > 1500:
        return "steps"
    n = len(NUMBER.findall(q))
    if EXPRESSION.search(q) or n >= 2 and ASKS_HOW_MUCH.search(q) and not re.match(r"(?:who|when|where)\b", q, re.I):
        return "sums"
    if LOOKUP.match(q) and len(q) <= 240 and not PERSONAL.search(q):
        return "web"
    return "steps"


def number(answer: str) -> Optional[float]:
    """The number an answer ends on."""
    text = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", answer.replace("\\,", "").replace("\\$", "$"))
    said = re.findall(r"answer[^\w-]*(?:is|=|:)?[^\w-]*[$€£₹]?\s*(-?\d[\d,]*(?:\.\d+)?)", text, re.I) \
        or re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?", text)
    try:
        return round(float(said[-1].replace(",", "")), 6) if said else None
    except ValueError:
        return None


def agree(answers: List[str]) -> tuple:
    """(which answer to give, how many of them say the same). The first of the number most of them end on."""
    nums = [number(a) for a in answers]
    best, most = 0, 0
    for i, n in enumerate(nums):
        same = sum(1 for m in nums if m is not None and m == n)
        if same > most:
            best, most = i, same
    return best, most
