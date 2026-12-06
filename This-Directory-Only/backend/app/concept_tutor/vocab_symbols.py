"""Every code function, math operator and concept name a course's text puts in
front of the learner, found WITHOUT anyone declaring it (Seth, 2026-11-07:
"for the code functions, as well as the math functions converted to code, they
are detected automatically and have the prerequisite requirement ... just like
the way that ARENA did it").

term_prereqs.py checks words a course DECLARES (`authoring/<course>.terms.json`).
That misses whatever nobody thought to declare, which is how ARENA's
`new_syntax` went empty on most pages before `audit_lesson_syntax.py` read the
code itself. This module is that reader for course packs, and it reuses
ARENA's detector rather than a copy (`scripts/solution_symbols.collect`, the
same one `audit_solution_prereqs.py` ratchets drills with), so a symbol is
spelled the same on both sides: `numpy.linalg.inv`, `torch.zeros`,
`einops.rearrange`, `Tensor.sum`, `builtin.zip`.

Three kinds of symbol, one key space:

  code      every ```python fence, inline `code` span that parses, and a code
            part's setup + starter + model code + test calls (one chunk, so
            names the setup binds are not reported)
  math      LaTeX operators converted to a code-style key: \\operatorname{Var}
            and plain-text Var(X) -> math.Var, \\mathbb{E} and E[X] -> math.E,
            \\nabla -> math.nabla, \\sum -> math.sum. School arithmetic
            (sqrt, frac, log, exp, sin, max, ...) is BACKGROUND and never reported.
  concept   every concept's title and aliases: naming a concept is using it

`detect(text, code_chunks)` returns the code and math keys; concept names are
regex rows term_prereqs builds from the pack itself (`concept_name_rows`).
"""
from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path

# Repo `scripts/` (ARENA's detector). In the backend image the two files are
# copied to the same relative place (Dockerfile + .dockerignore whitelist).
_SCRIPTS = Path(__file__).resolve().parents[4] / "scripts"


@lru_cache(maxsize=1)
def _detector():
    """(collect, aliases, ASSUMED) from ARENA's audit. Raises ImportError when
    the files are missing: a gate that silently stops seeing code is worse
    than one that refuses to run."""
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))
    from audit_lesson_syntax import ASSUMED  # noqa: E402
    from solution_symbols import aliases, collect  # noqa: E402
    return collect, aliases, frozenset(ASSUMED)


# Imports a course snippet may take for granted (lesson fences rarely repeat
# them). Prepended only to resolve `np.linalg.inv` to `numpy.linalg.inv`; the
# prelude's own symbols are never reported.
PRELUDE = ("import numpy as np\nimport pandas as pd\nimport torch\n"
           "import torch.nn.functional as F\nimport einops\n")
_PRELUDE_LINES = PRELUDE.count("\n")

# Every fence is consumed (so its body never reads as prose), but only an
# unlabeled or Python one is read as code: a ```js fence is not Python.
FENCE = re.compile(r"```[ \t]*([^\n]*)\n(.*?)```", re.S)
PY_FENCE = re.compile(r"(?:python3?|py|ipython|pycon)?", re.I)
INLINE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")
# Namespaces that are grammar, not a function anyone teaches.
_NOT_FUNCTIONS = ("syntax.", "import.", "undefined.")
# A course snippet often reaches into a library it never imports; the base
# then names the module, not a variable.
KNOWN_MODULES = frozenset({"scipy", "sklearn", "statsmodels", "sympy", "jax", "math",
                           "random", "itertools", "functools", "collections", "re"})

# ---------------------------------------------------------------- math ----
# Operators a learner has to be TAUGHT. Each LaTeX spelling maps to one key.
MATH_MACROS = {
    "sum": "sum", "prod": "prod", "int": "int", "iint": "int", "oint": "int",
    "lim": "lim", "limsup": "limsup", "liminf": "liminf", "sup": "sup", "inf": "inf",
    "nabla": "nabla", "partial": "partial", "det": "det", "tr": "tr", "Tr": "tr",
    "Pr": "P", "argmax": "argmax", "argmin": "argmin", "dim": "dim", "ker": "ker",
    "deg": "deg", "gcd": "gcd", "binom": "binom", "choose": "binom",
    "otimes": "otimes", "oplus": "oplus", "odot": "odot", "circledast": "conv",
    "perp": "perp", "propto": "propto", "sim": "sim", "simiid": "sim",
    "xrightarrow": "converges", "to_p": "plim", "plim": "plim", "Var": "Var",
    "Cov": "Cov", "Corr": "Corr", "E": "E", "KL": "KL", "rank": "rank", "diag": "diag",
}
# Taught before any course starts (the course's stated audience has them).
MATH_BACKGROUND = frozenset({
    "sqrt", "frac", "log", "ln", "exp", "sin", "cos", "tan", "max", "min", "abs",
    "cdot", "times", "pm", "le", "ge", "ne", "approx", "infty", "sim", "propto",
    "converges", "perp",
})
_BB = {"E": "E", "P": "P", "V": "Var"}            # \mathbb{E}[X] -> math.E
_CAL = {"N": "Normal"}                             # \mathcal{N}(0, 1) -> math.Normal
LATEX = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)
_OPNAME = re.compile(r"\\operatorname\*?\{([A-Za-z]+)\}")
# \mathrm{Var}(X) is an operator; \mathrm{exper}_i is a variable's name, so a
# subscript alone does not count.
_MATHRM = re.compile(r"\\(?:mathrm|text|mathsf)\{([A-Za-z]{2,})\}\s*(?=[(\[]|\\left|\\bigl?|\\Bigl?)")
_FONT = re.compile(r"\\(mathbb|mathcal)\{([A-Za-z])\}")
_MACRO = re.compile(r"\\([A-Za-z]+)")
# The same operators written as plain text, i.e. already in code form.
_PLAIN = re.compile(r"(?<![\\\w.])(Var|Cov|Corr|plim|argmax|argmin|tr|det|rank|diag|KL)\s*(?=\()"
                    r"|(?<![\\\w.])(E)\s*(?=\[)")


# One key per operator whatever its capitalisation (\operatorname{var} = Var).
_CANON = {"var": "Var", "cov": "Cov", "corr": "Corr", "plim": "plim", "tr": "tr", "kl": "KL"}


def _math_key(name: str) -> str | None:
    name = _CANON.get(name.lower(), name)
    key = MATH_MACROS.get(name, name)
    return None if key in MATH_BACKGROUND else f"math.{key}"


def math_symbols(text: str) -> set[str]:
    """Operator keys in every LaTeX region of `text`, plus the plain-text
    spellings (Var(X), E[X]) outside them."""
    out: set[str] = set()
    for m in LATEX.finditer(text):
        tex = next(g for g in m.groups() if g is not None)
        for name in _OPNAME.findall(tex) + _MATHRM.findall(tex):
            if (k := _math_key(name)):
                out.add(k)
        for font, letter in _FONT.findall(tex):
            name = (_BB if font == "mathbb" else _CAL).get(letter)
            if name and (k := _math_key(name)):
                out.add(k)
        stripped = _OPNAME.sub(" ", _FONT.sub(" ", tex))
        for name in _MACRO.findall(stripped):
            if name in MATH_MACROS and (k := _math_key(name)):
                out.add(k)
    for a, b in _PLAIN.findall(LATEX.sub(" ", text)):
        if (k := _math_key(a or b)):
            out.add(k)
    return out


# ---------------------------------------------------------------- code ----
def _code_symbols(source: str) -> set[str]:
    collect, _, assumed = _detector()
    found = collect(PRELUDE + source)
    if not found and source.strip():
        found = collect(source)          # a snippet that fights the prelude
    out = set()
    for s in found:
        base = s.split("#", 1)[0]       # kwargs ride with their function
        if base.startswith("undefined.") and base.count(".") >= 2:
            # `X.T` on data the text never binds: a method/attribute on a value
            # (ARENA files it as Tensor.<attr>); `scipy.stats.norm` a module path.
            root, _, dotted = base[len("undefined."):].partition(".")
            base = f"{root}.{dotted}" if root in KNOWN_MODULES else f"Tensor.{dotted.rsplit('.', 1)[-1]}"
        if base.startswith(_NOT_FUNCTIONS) or base in assumed:
            continue
        out.add(base)
    # `scipy.stats.norm.cdf` also reports each link of its chain; the call is the symbol
    return {s for s in out if s.startswith("Tensor.") or not any(o.startswith(s + ".") for o in out)}


def code_chunks(text: str) -> list[str]:
    """Python a string shows: its fences, and inline spans that parse as code
    and actually CALL or reach into something (`np.mean(x)`, `X.T`), so
    prose spans like `n` or `beta` are not read as builtins."""
    chunks = [body for lang, body in FENCE.findall(text) if PY_FENCE.fullmatch(lang.strip().split(" ")[0])]
    rest = FENCE.sub(" ", text)
    for span in INLINE.findall(rest):
        if re.search(r"[\w\)\]]\s*\(|\w\.\w", span):
            chunks.append(span)
    return chunks


def code_symbols(chunks) -> set[str]:
    out: set[str] = set()
    for c in chunks:
        if c and c.strip():
            out |= _code_symbols(c)
    return out


def detect(text: str, extra_code=()) -> set[str]:
    """Code + math keys in learner-facing `text`, plus `extra_code` chunks
    (a code part's setup/starter/model/test calls, joined by the caller)."""
    return code_symbols(code_chunks(text) + list(extra_code)) | math_symbols(text)


def spellings(symbol: str) -> set[str]:
    """Every declaration that satisfies `symbol` (ARENA's receiver aliasing:
    `xs.append` reports Tensor.append and a page may declare list.append)."""
    if symbol.startswith("math."):
        return {symbol}
    return set(_detector()[1](symbol))


# -------------------------------------------------------- concept names ----
_WS = str.maketrans("\n\t\r", "   ")
_ASCII_WORD = re.compile(r"[A-Za-z0-9_-]")


def name_needles(names) -> list[tuple[str, bool]]:
    """(needle, case_sensitive) for a concept's title + aliases: plain substring
    search, so hundreds of names over a big course stay fast. Acronyms (all
    capitals, <= 6 letters) are case-sensitive; names under 3 characters (2
    for CJK) are skipped."""
    out = []
    for n in sorted({" ".join(n.split()) for n in names if n and n.strip()}, key=len, reverse=True):
        cjk = any(ord(ch) > 0x2E80 for ch in n)
        if len(n) < (2 if cjk else 3):
            continue
        acronym = bool(re.fullmatch(r"[A-Z0-9]{2,6}s?", n))
        out.append((n if acronym else n.lower(), acronym))
    return out


class NameIndex:
    """Where needles occur in one joined text: case-folded and whitespace-
    normalised copies are built once. An ASCII edge of a needle must sit at a
    word boundary (`OLS` is not in `TOOLS`); CJK has no word spaces, so a CJK
    edge needs none."""

    def __init__(self, text: str):
        self.raw = text.translate(_WS)
        self.low = self.raw.lower()

    def find(self, needle: str, case_sensitive: bool):
        hay = self.raw if case_sensitive else self.low
        at = hay.find(needle)
        while at != -1:
            end = at + len(needle)
            if not ((_ASCII_WORD.match(needle[0]) and at and _ASCII_WORD.match(hay[at - 1]))
                    or (_ASCII_WORD.match(needle[-1]) and end < len(hay) and _ASCII_WORD.match(hay[end]))):
                yield at
            at = hay.find(needle, at + 1)
