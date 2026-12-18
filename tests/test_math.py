"""Math the models write in LaTeX is shown as readable math (terminal: plain text)."""
from tlav import texmath


def test_the_screenshot_answer_reads_properly():
    ans = (r"The value of $\sin 30^\circ$ (or $\sin \frac{\pi}{6}$) is $\frac{1}{2}$. "
           r"By the definition of sine ($\frac{\text{Opposite}}{\text{Hypotenuse}}$), this ratio is $0.5$.")
    out = texmath.render(ans)
    assert out == ("The value of sin 30° (or sin π/6) is ½. "
                   "By the definition of sine (Opposite/Hypotenuse), this ratio is 0.5.")


def test_common_math():
    r = texmath.render
    assert r(r"$$x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}$$") == "x = (−b ± √(b² − 4ac))/2a"
    assert r(r"\(E = mc^2\)") == "E = mc²" and r(r"$x_1 + x_2$") == "x₁ + x₂"
    assert r(r"$\alpha \le \beta$, $a \times b \neq 0$, $\sqrt[3]{27} = 3$") == "α ≤ β, a × b ≠ 0, ∛27 = 3"


def test_money_stays_money():
    for t in ("It costs $5 and $10.", "Pay $2.50 now and $3 later.", "$100 is a lot"):
        assert texmath.render(t) == t


def test_streamed_math_is_the_same_whatever_the_pieces():
    ans = ("Area:\n\\[\nA = \\pi r^2\n\\]\nand \\(x^2\\) and $$y_1$$, $\\sin 30^\\circ$, money $5 and $10, "
           "and $\\frac{1}{2}$")
    whole = texmath.render(ans)
    for n in range(1, 9):
        s = texmath.Stream()
        out = "".join(s.feed(ans[i:i + n]) for i in range(0, len(ans), n)) + s.flush()
        assert out == whole, n
    assert "\\" not in whole and "$5 and $10" in whole and "½" in whole


def test_a_boxed_final_answer_reads_as_the_answer():
    # maths models (DeepSeek R1, Qwen Math) end with \boxed{...}
    assert texmath.render(r"\[ \boxed{391} \]") == "391"
    assert texmath.render(r"so $\boxed{\frac{1}{2}}$") == "so ½"
