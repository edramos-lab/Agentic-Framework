"""Package a finished run as a zip that Overleaf can compile."""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

from .latex import (
    dedupe_floats,
    drop_missing_figures,
    disable_unused_bibliography,
    escape_bibtex,
    typeset_safe,
    restrict_citations,
    strip_fences,
    fix_bibtex_authors,
    drop_unreadable_entries,
    fix_undefined_refs,
)

_BIB_KEY = re.compile(r"^@\w+\{([^,\s]+),", re.M)
_BIB_TEXT = re.compile(r"^(\s*(?:title|author|journal)\s*=\s*\{)(.*)(\},?)$", re.M)
_INCLUDE = re.compile(r"(\\includegraphics(?:\[[^\]]*\])?\{)([^}]*)(\})")
_FIGURE_EXT = (".pdf", ".png", ".jpg", ".jpeg")
_TABLE_INPUT = re.compile(r"\\input\{([^}]*)\}")  # anywhere: the width control may have wrapped it in an adjustbox on the same line
_NOISE = {"tab", "table", "tables", "tex"}
_SYNONYMS = {"seg": "segmentation", "results": "scores", "result": "scores", "xai": "explanation", "edge": "tensorrt", "jetson": "tensorrt"}


class NoManuscript(Exception):
    """The run has no manuscript to package yet."""


def _first(out_dir: Path, *names: str) -> Path | None:
    return next((p for n in names if (p := out_dir / n).is_file()), None)


def _tokens(name: str) -> set[str]:
    words = re.split(r"[^a-z]+", re.sub(r"\d+", " ", Path(name).stem.lower()))
    return {_SYNONYMS.get(w, w) for w in words if w and w not in _NOISE}


def link_tables(tex: str, out_dir: Path, inline: bool = False) -> tuple[str, dict[str, str], list[str]]:
    """Point every \\input{...} at a table the experiment step wrote (the writer invents the file names).

    Returns the new text, the files to pack as {zip path: file text} and the inputs that matched nothing (commented out)."""
    found = {p: _tokens(p.name.split("_", 1)[-1]) for p in sorted((out_dir / "experimentagent").glob("*_table.tex"))} \
        if (out_dir / "experimentagent").is_dir() else {}
    packed: dict[str, str] = {}
    missing: list[str] = []

    def fix(m: re.Match) -> str:
        want = _tokens(m.group(1))
        best, score = None, 0.0
        for path, have in found.items():
            if want and have:
                j = len(want & have) / len(want | have)
                if j > score:
                    best, score = path, j
        if best is None or score < 0.34:
            missing.append(m.group(1))
            return "\\relax"  # the table file does not exist: nothing to read in
        name = f"tables/{best.name}"
        packed[name] = best.read_text(encoding="utf-8")
        if inline:  # the table's own text, so it can be compared with a copy the writer typed
            return packed[name].strip()
        return f"\\input{{{name}}}"

    return _TABLE_INPUT.sub(fix, tex), packed, missing


def build_overleaf_zip(out_dir: Path, tex: str | None = None) -> bytes:
    """Return the bytes of a zip holding main.tex, references.bib and figures/ (tex: the manuscript text, when it is not on disk yet)."""
    if tex is None:
        tex_path = _first(out_dir, "refinementagent/manuscript_final.tex", "writingagent/manuscript.tex")
        if tex_path is None:
            raise NoManuscript("this run has no manuscript yet")
        tex = tex_path.read_text(encoding="utf-8")
    tex = typeset_safe(strip_fences(tex))

    bib_path = _first(out_dir, "literatureagent/references.bib", "writingagent/references.bib")
    bib = bib_path.read_text(encoding="utf-8") if bib_path else ""
    bib = fix_bibtex_authors(bib)  # "A, B, C" -> "A and B and C": BibTeX stops on a name with too many commas
    bib = _BIB_TEXT.sub(lambda m: m.group(1) + escape_bibtex(m.group(2)) + m.group(3), bib)
    bib = drop_unreadable_entries(bib)  # a title in a script pdflatex cannot print

    # Figures the plotting agent produced, by file stem
    figures = {p.stem: p for p in sorted((out_dir / "plottingagent").glob("*"))
               if p.suffix.lower() in _FIGURE_EXT} if (out_dir / "plottingagent").is_dir() else {}
    used: dict[str, Path] = {}

    def point_at_figure(m: re.Match) -> str:
        ref = Path(m.group(2))
        src = figures.get(ref.stem)
        if src is None:
            return m.group(0)
        used[src.name] = src
        return f"{m.group(1)}figures/{src.name}{m.group(3)}"

    tex = _INCLUDE.sub(point_at_figure, tex)
    tex, tables, _ = link_tables(tex, out_dir)
    tex, _ = restrict_citations(tex, set(_BIB_KEY.findall(bib)))
    tex, _ = drop_missing_figures(tex, {Path(n).stem for n in used})
    tex, _ = dedupe_floats(tex)
    tex, _, _ = fix_undefined_refs(tex)
    if "\\end{document}" not in tex:
        tex += "\n\\bibliographystyle{IEEEtran}\n\\bibliography{references}\n\n\\end{document}\n"
    tex = disable_unused_bibliography(tex)
    tex = re.sub(r"\n{3,}", "\n\n", tex)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("main.tex", tex)
        z.writestr("references.bib", bib)
        for name, text in tables.items():
            z.writestr(name, text)
        for name, path in used.items():
            z.write(path, f"figures/{name}")
            if path.with_suffix(".drawio").exists():  # an editable copy of a flow diagram
                z.write(path.with_suffix(".drawio"), f"figures/{path.stem}.drawio")
    return buf.getvalue()


def inline_tables(tex: str, out_dir: Path) -> str:
    """Replace every \\input of an experiment table by the table's text (an \\input that matches no table is dropped)."""
    return link_tables(tex, out_dir, inline=True)[0]
