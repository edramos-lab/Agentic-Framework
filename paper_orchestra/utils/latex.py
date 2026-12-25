"""Small LaTeX clean-up helpers shared by the writing and refinement agents."""

from __future__ import annotations

import re
from pathlib import Path

_CITE = re.compile(r"[ \t]*\\(cite[a-zA-Z]*)\s*(\[[^\]]*\])?\s*\{([^}]*)\}")


def strip_fences(text: str) -> str:
    """Remove markdown code-fence lines an LLM may wrap around LaTeX."""
    return "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("```")).strip() + "\n"


def restrict_citations(latex: str, valid_keys: set[str]) -> tuple[str, list[str]]:
    """Drop every cited key that is not in valid_keys.

    A \\cite left with no valid key is removed.  Returns the new source and the
    keys that were removed, so callers can log them.
    """
    removed: list[str] = []

    def fix(m: re.Match) -> str:
        keys = [k.strip() for k in m.group(3).split(",") if k.strip()]
        kept = [k for k in keys if k in valid_keys]
        removed.extend(k for k in keys if k not in valid_keys)
        if not kept:
            return ""
        return f"{m.group(0)[: m.start(1) - m.start(0)]}{m.group(1)}{m.group(2) or ''}{{{','.join(kept)}}}"

    return _CITE.sub(fix, latex), removed


def disable_unused_bibliography(latex: str) -> str:
    """Comment out \\bibliography when nothing is cited; an empty list breaks the build."""
    if re.search(r"\\cite[a-zA-Z]*\s*(\[[^\]]*\])?\s*\{", latex):
        return latex
    return re.sub(r"^(\\bibliography(?:style)?\{)", r"% \1", latex, flags=re.M)


_PUNCTUATION = {"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "--", "\u2014": "---", "\u2212": "-",
                "\u2018": "`", "\u2019": "'", "\u201c": "``", "\u201d": "''", "\u00a0": " ", "\u2009": " ", "\u200b": "", "\u202f": " ", "\u2002": " ", "\u2003": " ",
                "\u2007": " ", "\u2008": " ", "\u200a": " "}


def latex_safe(text: str) -> str:
    """Make text typesettable by pdflatex: typographic punctuation to its LaTeX form, letters outside Latin-1 (which
    need another font encoding) to the plain letter, anything else (e.g. Thai) dropped."""
    import unicodedata

    out = []
    for ch in text:
        ch = _PUNCTUATION.get(ch, ch)
        if all(ord(c) < 256 for c in ch):
            out.append(ch)
            continue
        out.append("".join(c for c in unicodedata.normalize("NFKD", ch) if ord(c) < 128))
    return "".join(out)


def typeset_safe(text: str) -> str:
    """Replace typographic punctuation and spaces pdflatex cannot read (U+202F, U+2212, ...) by their plain forms; nothing else changes."""
    return "".join(_PUNCTUATION.get(ch, ch) for ch in text)


def escape_bibtex(value: str) -> str:
    """Escape the characters that break a BibTeX text field (& % # and a bare _), keeping existing escapes and math, and make it pdflatex-safe."""
    parts = latex_safe(value).split("$")  # even parts are text, odd parts are inside $...$ and keep their _
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"(?<!\\)([&%#_])", r"\\\1", parts[i])
    return "$".join(parts)


def drop_unreadable_entries(bib: str) -> str:
    """Remove BibTeX entries whose title has no readable text (a title in a script pdflatex cannot print)."""
    def keep(m: re.Match) -> str:
        title = re.search(r"title\s*=\s*\{(.*?)\},?\s*\n", m.group(0), re.S)
        letters = len(re.findall(r"[A-Za-z]", title.group(1))) if title else 0
        return m.group(0) if letters >= 8 else ""

    return re.sub(r"@\w+\{[^,\s]+,.*?\n\}\n?", keep, bib, flags=re.S)


def pin_figures(latex: str) -> tuple[str, int]:
    """Give every single-column figure the placement [H] (the figure stays where the text puts it) and load the float package.

    figure* cannot take [H], so it keeps its own placement.  Returns the source and the number of figures changed.
    """
    latex, n = re.subn(r"\\begin\{figure\}(?:\[[^\]]*\])?", lambda m: "\\begin{figure}[H]" if m.group(0) != "\\begin{figure}[H]" else m.group(0), latex)
    if "[H]" in latex and not re.search(r"\\usepackage(?:\[[^\]]*\])?\{[^}]*\bfloat\b[^}]*\}", latex):
        latex = re.sub(r"(\\documentclass(?:\[[^\]]*\])?\{[^}]*\}[^\n]*\n)", lambda m: m.group(1) + "\\usepackage{float}\n", latex, count=1)
    return latex, n


_FLOAT = re.compile(r"\\begin\{(figure\*?|table\*?)\}.*?\\end\{\1\}", re.S)


def dedupe_floats(latex: str) -> tuple[str, int]:
    """Drop figure/table environments whose \\label already appeared in an earlier one.

    Returns the new source and how many floats were removed.
    """
    seen: set[str] = set()
    removed = 0

    def check(m: re.Match) -> str:
        nonlocal removed
        labels = re.findall(r"\\label\{([^}]*)\}", m.group(0))
        if labels and all(l in seen for l in labels):
            removed += 1
            return ""
        seen.update(labels)
        return m.group(0)

    return _FLOAT.sub(check, latex), removed


_GRAPHIC = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}")


def drop_missing_figures(latex: str, available_stems: set[str]) -> tuple[str, list[str]]:
    """Remove figure environments whose image is not among available_stems (file names without extension).

    Returns the new source and the image names that were missing.
    """
    missing: list[str] = []

    def check(m: re.Match) -> str:
        for ref in _GRAPHIC.findall(m.group(0)):
            if Path(ref).stem not in available_stems:
                missing.append(ref)
                return ""
        return m.group(0)

    fig = re.compile(r"\\begin\{(figure\*?)\}.*?\\end\{\1\}", re.S)
    return fig.sub(check, latex), missing


_ENV = re.compile(r"\\(begin|end)\{([A-Za-z*]+)\}")
_DANGLING = re.compile(r"(?:~?\\(?:ref|eqref|cite[a-zA-Z]*|label|begin|end|textbf|textit|emph|caption|includegraphics)\s*(?:\[[^\]]*)?)\s*$")


def _uncommented(latex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in latex.splitlines())


def unclosed_environments(latex: str) -> list[str]:
    """Names of \\begin{...} environments that are never closed, outermost first (a cut-off section leaves some)."""
    stack: list[str] = []
    for kind, name in _ENV.findall(_uncommented(latex)):
        if kind == "begin":
            stack.append(name)
        elif name in stack:
            while stack and stack.pop() != name:
                pass
    return stack


def looks_cut_off(latex: str) -> list[str]:
    """Why a piece of LaTeX looks cut off (empty list when it does not): unclosed environments, a dangling command."""
    problems = [f"unclosed environment: {n}" for n in unclosed_environments(latex)]
    body = _uncommented(latex).rstrip()
    if _DANGLING.search(body):
        problems.append("ends in the middle of a command")
    return problems


def close_cut_off(latex: str) -> str:
    """Last resort for a section that is still cut off: drop a dangling command and close the open environments."""
    body = latex.rstrip()
    body = _DANGLING.sub("", body).rstrip()
    closers = "".join(f"\\end{{{n}}}\n" for n in reversed(unclosed_environments(body)))
    return body + "\n" + closers


def split_author_list(name: str) -> list[str]:
    """One BibTeX author per item.  A record sometimes holds a whole list as one name ("A B, C D, E F"); BibTeX reads
    that as a single name with too many commas and stops.  One comma ("Last, First") is a normal name and is kept."""
    name = name.strip()
    if name.count(",") >= 2 and " and " not in name:
        return [part.strip() for part in name.split(",") if part.strip()]
    return [name] if name else []


def fix_bibtex_authors(bib: str) -> str:
    """Rewrite author fields whose names are separated by commas instead of "and"."""
    def fix(m: re.Match) -> str:
        value = m.group(2)
        if value.count(",") >= 2 and " and " not in value:
            value = " and ".join(split_author_list(value))
        return m.group(1) + value + m.group(3)

    return re.sub(r"^(\s*author\s*=\s*\{)(.*)(\},?)$", fix, bib, flags=re.M)


_REF = re.compile(r"\\(ref|eqref|autoref|cref)\{([^}]+)\}")
_LABEL = re.compile(r"\\label\{([^}]+)\}")


def _by_caption(latex: str, label: str, kind: str, defined: set[str]) -> str | None:
    """The label of the float whose caption shares the most words with the sentence that cites `label` (None if unclear)."""
    float_re = re.compile(r"\\begin\{(figure\*?|table\*?)\}(.*?)\\end\{\1\}", re.S)
    captions = {}
    for m in float_re.finditer(latex):
        cap, lab = re.search(r"\\caption\{(.*)\}", m.group(2)), _LABEL.search(m.group(2))
        if cap and lab and lab.group(1) in defined and lab.group(1).startswith(kind):
            captions[lab.group(1)] = cap.group(1)
    sentences = [x for x in re.split(r"(?<=[.!?])\s+", latex) if "{" + label + "}" in x]
    if not captions or not sentences:
        return None
    significant = lambda text: {w for w in re.findall(r"[a-z]{5,}", text.lower())} - {"table", "figure", "reports", "shows", "using"}
    context = significant(sentences[0])
    scored = sorted(((len(context & significant(c)), lab) for lab, c in captions.items()), reverse=True)
    return scored[0][1] if scored[0][0] > 0 and (len(scored) == 1 or scored[1][0] < scored[0][0]) else None


def _label_heading(latex: str, label: str) -> str | None:
    """Add \\label{label} after the one \\section/\\subsection whose title shares word stems with it (sec:methods -> Methodology)."""
    stems = lambda text: {w[:4] for w in re.findall(r"[a-z]{4,}", text.lower())}
    want = stems(label.split(":", 1)[-1].replace("_", " "))
    heads = [(len(want & stems(m.group(2))), m) for m in re.finditer(r"\\(section|subsection)\*?\{([^}]*)\}", latex)]
    heads = sorted(((n, m) for n, m in heads if n > 0), key=lambda x: -x[0])
    if not heads or (len(heads) > 1 and heads[1][0] == heads[0][0]):
        return None
    m = heads[0][1]
    return latex[:m.end()] + f"\\label{{{label}}}" + latex[m.end():]


def fix_undefined_refs(latex: str) -> tuple[str, dict[str, str], list[str]]:
    """Point a \\ref to a label that does not exist at the defined label of the same kind (tab:, fig:, sec:) that shares
    the most words with it (tab:probe_results -> tab:probe), when exactly one does.  Returns the new source, the labels it
    remapped, and the ones it could not resolve."""
    defined = set(_LABEL.findall(latex))
    words = lambda label: set(re.split(r"[_:\-]+", label.lower())) - {"tab", "fig", "sec", "eq", "results", "result"}
    remap: dict[str, str] = {}
    unresolved: list[str] = []
    for label in dict.fromkeys(m.group(2) for m in _REF.finditer(latex)):
        if label in defined:
            continue
        kind = label.split(":", 1)[0] + ":" if ":" in label else ""
        scored = sorted(((len(words(label) & words(d)), d) for d in defined if d.startswith(kind)), reverse=True)
        if scored and scored[0][0] > 0 and (len(scored) == 1 or scored[1][0] < scored[0][0]):
            remap[label] = scored[0][1]
            continue
        guess = _by_caption(latex, label, kind, defined)
        if guess:
            remap[label] = guess
        else:
            labelled = _label_heading(latex, label) if kind == "sec:" else None
            if labelled is None:
                unresolved.append(label)
            else:
                latex = labelled  # the heading now carries the label
                defined.add(label)
    if remap:
        latex = _REF.sub(lambda m: f"\\{m.group(1)}{{{remap.get(m.group(2), m.group(2))}}}", latex)
    return latex, remap, unresolved


def _tex_text(text: str) -> str:
    """Escape the characters LaTeX reads as commands, leaving those already escaped alone."""
    return re.sub(r"(?<!\\)([%&_#$])", r"\\\1", text)


def ensure_figures(latex: str, figures: list[tuple[str, str, str]]) -> tuple[str, list[str]]:
    """Make every planned figure appear with its image.

    figures: (label, file stem, caption) of the figures the section's plan lists.  The writer often leaves a figure
    environment without \\includegraphics (a "% Placeholder" comment) or skips the figure; a result figure that was drawn
    must reach the paper, so the image is put into the environment that carries its label (or the start of its caption),
    and a figure the text never placed is appended as an environment of its own.  Returns the source and the labels added.
    """
    added: list[str] = []
    for label, stem, caption in figures:
        if re.search(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*" + re.escape(stem) + r"\}", latex):
            continue
        graphic = f"\\includegraphics[width=\\columnwidth]{{{stem}}}"
        head = re.escape(caption[:40]) if caption else None
        fig = re.compile(r"\\begin\{(figure\*?)\}.*?\\end\{\1\}", re.S)
        done = False

        def fill(m: re.Match) -> str:
            nonlocal done
            body = m.group(0)
            if done or _GRAPHIC.search(body):
                return body
            if f"\\label{{{label}}}" not in body and not (head and re.search(head, body)):
                return body
            done = True
            body = re.sub(r"^[ \t]*%.*placeholder.*\n", "", body, flags=re.I | re.M)
            if "\\centering" in body:
                return body.replace("\\centering", "\\centering\n" + graphic, 1)
            return re.sub(r"(\\begin\{figure\*?\}(?:\[[^\]]*\])?)", lambda k: k.group(1) + "\n" + graphic, body, count=1)

        latex = fig.sub(fill, latex)
        if not done:
            latex = latex.rstrip() + (f"\n\n\\begin{{figure}}[H]\n\\centering\n{graphic}\n"
                                      f"\\caption{{{_tex_text(caption)}}}\n\\label{{{label}}}\n\\end{{figure}}\n")
        added.append(label)
    return latex, added


# ----- tables: duplicates and width ---------------------------------------------------------------------------------

_TABLE = re.compile(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", re.S)
_TABULAR = re.compile(r"\\begin\{tabular\}.*?\\end\{tabular\}", re.S)


def _table_key(table: str) -> tuple[frozenset, int]:
    """What a table is about: the first-column cells of its body rows, and its number of columns."""
    body = _TABULAR.search(table)
    if not body:
        return frozenset(), 0
    rows = [r for r in re.split(r"\\\\", body.group(0)) if "&" in r]
    cells = [re.sub(r"\\[a-zA-Z]+\{?|[{}$~\\]", "", r.split("&")[0]).strip().lower() for r in rows[1:]]  # row 0 is the header
    return frozenset(c for c in cells if c), max((r.count("&") + 1 for r in rows), default=0)


def dedupe_tables(latex: str) -> tuple[str, list[tuple[str, str]]]:
    """Remove a table that repeats an earlier one under another label (the writer types its own copy of a table the experiment
    step already supplies).  Two tables repeat each other when at least 3 body rows carry the same row labels (Jaccard >= 0.75).
    The one with more columns is kept; references to the removed label are pointed at the kept one.

    Returns the new source and [(removed label, kept label), ...]."""
    tables = list(_TABLE.finditer(latex))
    info = []
    for m in tables:
        key, cols = _table_key(m.group(0))
        label = re.search(r"\\label\{([^}]*)\}", m.group(0))
        info.append((m, key, cols, label.group(1) if label else ""))
    drop: dict[int, int] = {}
    for i, (_, ki, ci, _) in enumerate(info):
        for j in range(i):
            if j in drop or i in drop:
                continue
            kj = info[j][1]
            if len(ki) >= 3 and len(kj) >= 3 and len(ki & kj) / len(ki | kj) >= 0.75:
                loser, winner = (i, j) if ci <= info[j][2] else (j, i)
                drop[loser] = winner
    removed = []
    for loser, winner in sorted(drop.items(), reverse=True):
        m = info[loser][0]
        latex = latex[:m.start()] + latex[m.end():]
        removed.append((info[loser][3], info[winner][3]))
    for old, new in removed:
        if old and new:
            latex = re.sub(r"(\\(?:auto|c|C)?ref\{)" + re.escape(old) + r"\}", lambda mm: mm.group(1) + new + "}", latex)
    return latex, removed


def fit_floats(latex: str) -> tuple[str, int]:
    """Keep every table and figure inside its column, so nothing overlaps the neighbouring column or the margin.

    A single-column float cannot hold \\textwidth: its images get \\columnwidth.  A tabular is wrapped in an adjustbox that only
    shrinks it (max width), never stretches it; a starred float (two columns wide) fits \\textwidth.  The adjustbox package is added
    to the preamble when a table needed it.  Returns the new source and how many floats were changed."""
    changed = 0

    def fit(m: re.Match) -> str:
        nonlocal changed
        env, text = m.group(1), m.group(0)
        wide = env.endswith("*")
        width = r"\textwidth" if wide else r"\columnwidth"
        new = text
        if not wide:
            new = re.sub(r"(\\includegraphics\[[^\]]*?)\\textwidth", lambda g: g.group(1) + "\\columnwidth", new)
        if "adjustbox" not in new and "resizebox" not in new:  # a table, or a tabular the writer put inside a figure
            new = _TABULAR.sub(lambda t: "\\begin{adjustbox}{max width=" + width + "}\n" + t.group(0) + "\n\\end{adjustbox}", new)
            # a table the experiment step wrote to its own file is read in with \\input: its tabular is not in this text
            new = re.sub(r"^([ \t]*)(\\input\{[^}]*\})[ \t]*$", lambda t: t.group(1) + "\\begin{adjustbox}{max width=" + width + "}" + t.group(2) + "\\end{adjustbox}", new, flags=re.M)
        if new != text:
            changed += 1
        return new

    out = _FLOAT.sub(fit, latex)

    def wrap_input(line: str) -> str:
        nonlocal changed
        if "\\input{" in line and "adjustbox" not in line and not line.lstrip().startswith("%"):
            changed += 1
            return re.sub(r"\\input\{[^}]*\}", lambda t: "\\begin{adjustbox}{max width=\\columnwidth}" + t.group(0) + "\\end{adjustbox}", line)
        return line

    head, sep, body = out.partition("\\begin{document}")  # a table read in with \input outside any float is as wide as its file
    out = head + sep + "\n".join(wrap_input(l) for l in body.split("\n"))
    if "{adjustbox}" in out and not re.search(r"\\usepackage(?:\[[^\]]*\])?\{[^}]*adjustbox[^}]*\}", out):
        out = out.replace("\\begin{document}", "\\usepackage{adjustbox}\n\\begin{document}", 1)
    return out, changed
