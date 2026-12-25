"""Step 5b — Content Refinement Agent.

Iteratively revises the manuscript based on AgentReview feedback
until the gains stop (or max cycles reached).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..base_agent import BaseAgent
from ..utils.overleaf import inline_tables
from ..utils.latex import dedupe_floats, dedupe_tables, disable_unused_bibliography, fit_floats, restrict_citations, strip_fences, typeset_safe
from ..utils.audit import audit_claims, drop_style_leaks, fix_numbers
from ..models import (
    ManuscriptDraft,
    PipelineState,
    RefinementOutput,
    ReviewScore,
    ReviewVerdict,
)
from .review_agent import ReviewAgent

REFINE_SYSTEM = """\
You are a Content Refinement agent for academic papers.  Given:
1. A LaTeX manuscript
2. Reviewer feedback with specific suggestions

Propose targeted edits that address the suggestions: improve clarity, make the paper consistent with itself (for
example the same numbering of the research questions in the introduction and the conclusion), strengthen weak
arguments, fix errors.

Return ONLY JSON: {"edits": [{"old": "...", "new": "..."}, ...]} with at most 12 edits.
- "old" is text copied EXACTLY from the manuscript and occurs in it exactly once; keep it short (a sentence or a
  paragraph), but long enough to be unique.
- "new" replaces it.
Rules:
- Never edit a table, a figure, an equation, a caption or a \\cite key; keep every number exactly as given.
- Do not add citations, and do not introduce any number, result, training run or experiment the manuscript does not
  already report.
- Do not suggest adding material that is already in the manuscript: the reviewer may have been shown only part of it.
"""


class RefinementAgent(BaseAgent):
    name = "RefinementAgent"

    def __init__(self, llm, work_dir, config, review_agent: ReviewAgent | None = None):
        super().__init__(llm, work_dir, config)
        self.review_agent = review_agent or ReviewAgent(llm, work_dir, config)
        self.max_cycles: int = config.get("max_cycles", 3)
        self.min_improvement: float = config.get("min_improvement", 0.2)

    def execute(self, state: PipelineState) -> PipelineState:
        if not state.draft:
            self.logger.warning("No draft — cannot refine.")
            return state

        current_latex = state.draft.latex_source
        review_history: list[ReviewScore] = []
        prev_score = 0.0
        stopped_reason = "max_cycles"

        for cycle in range(1, self.max_cycles + 1):
            self.logger.info("  Refinement cycle %d / %d", cycle, self.max_cycles)
            self.step(f"cycle{cycle}", f"Cycle {cycle}/{self.max_cycles}: review", "running")

            # Review the current version
            try:
                score = self.review_agent.review(current_latex, cycle, prev_score)
            except Exception as exc:  # the manuscript is already written; keep it rather than lose the run
                self.logger.error("  Review failed (%s); keeping the current manuscript.", str(exc)[:200])
                stopped_reason = "error"
                break
            self.step(f"cycle{cycle}", f"Cycle {cycle}/{self.max_cycles}: review", "success",
                      detail=f"score {score.overall_score:.1f}/10 · {score.verdict.value}")
            review_history.append(score)
            self._write(f"review_cycle_{cycle}.json", json.dumps(score.model_dump(), indent=2, default=str))

            self.logger.info(
                "    Score: %.1f | Verdict: %s",
                score.overall_score,
                score.verdict.value,
            )

            # Check stopping conditions
            if cycle > 1 and score.verdict == ReviewVerdict.DEGRADATION:
                self.logger.info("  ⛔ Degradation detected — reverting to previous version.")
                # Revert to previous version (don't apply this cycle's changes)
                stopped_reason = "no_improvement"
                break

            if cycle > 1 and score.verdict == ReviewVerdict.NEUTRAL:
                improvement = score.overall_score - prev_score
                if improvement < self.min_improvement:
                    self.logger.info("  ⏹ Gains stopped (Δ=%.2f < %.2f).", improvement, self.min_improvement)
                    stopped_reason = "no_improvement"
                    break

            # Refine based on feedback
            if cycle < self.max_cycles:  # Don't refine after last review
                try:
                    current_latex = self._refine(current_latex, score, self._valid_keys(state))
                    current_latex = self._audit(current_latex, state)  # a reviewer's suggestion can add a claim no experiment made
                except Exception as exc:
                    self.logger.error("  Refinement failed (%s); keeping the previous version.", str(exc)[:200])
                    stopped_reason = "error"
                    break
                self._write(f"manuscript_v{cycle + 1}.tex", current_latex)

            prev_score = score.overall_score

        # Compile final PDF
        final_tex_path = self._write("manuscript_final.tex", current_latex)
        pdf_path = self._compile_pdf(Path(final_tex_path))

        state.refinement = RefinementOutput(
            final_latex=current_latex,
            final_pdf_path=pdf_path,
            review_history=review_history,
            total_cycles=len(review_history),
            stopped_reason=stopped_reason,
        )
        return state

    def _audit(self, latex: str, state: PipelineState) -> str:
        latex, leaked = drop_style_leaks(latex, state, self.config.get("style_samples_path"))
        for x in leaked:
            self.logger.warning("  Removed a sentence taken from the writing samples (%s): %s", x["claim"], x["sentence"][:120])
        results = state.experiment_output.results if state.experiment_output else []
        if not results:
            return latex
        latex, removed = audit_claims(latex, results)
        for x in removed:
            self.logger.warning("  Removed an unsupported claim (%s): %s", x["claim"], x["sentence"][:120])
        latex, corrected = fix_numbers(latex, results)
        for c in corrected:
            self.logger.warning("  Corrected a number: %s %s -> %s %s", c["was"], c["unit"], c["now"], c["unit"])
        return latex

    # ----- refinement --------------------------------------------------------

    @staticmethod
    def _valid_keys(state: PipelineState) -> set[str]:
        return {e.cite_key for e in state.literature.bib_entries} if state.literature else set()

    PROTECTED = ("\\begin{table", "\\begin{tabular", "\\begin{figure", "\\includegraphics", "\\begin{equation",
                 "\\begin{align", "\\caption", "\\label")

    def _refine(self, latex: str, score: ReviewScore, valid_keys: set[str]) -> str:
        """Apply one round of reviewer-driven edits.

        The model returns edits, not the whole paper: a full rewrite does not fit its output limit, and an edit can
        be checked.  An edit is applied only if its text occurs exactly once, it leaves tables, figures, equations,
        captions and labels alone, and it introduces no number the manuscript does not already contain.
        """
        import re

        user_msg = (
            f"# Current Manuscript\n```latex\n{latex}\n```\n\n"
            f"# Reviewer Feedback (score: {score.overall_score}/10)\n"
            f"{score.feedback}\n\n"
            f"# Specific Suggestions\n"
            + "\n".join(f"- {s}" for s in score.suggestions)
        )
        raw = self._prompt_json(REFINE_SYSTEM, user_msg, max_tokens=8000)
        numbers = lambda t: set(re.findall(r"\d+(?:[.,]\d+)?", t))
        known = numbers(latex)
        applied = 0
        for e in (raw.get("edits") or [])[:12]:
            old, new = e.get("old", ""), e.get("new", "")
            why = ("old text not found exactly once" if not old or latex.count(old) != 1
                   else "touches a table, figure, equation, caption or label" if any(m in old or m in new for m in self.PROTECTED)
                   else "introduces new numbers: " + ", ".join(sorted(numbers(new) - known)) if numbers(new) - known
                   else "")
            if why:
                self.logger.warning("  Edit skipped (%s): %s", why, old[:70].replace("\n", " "))
                continue
            latex = latex.replace(old, new, 1)
            applied += 1
        self.logger.info("  Applied %d of %d proposed edits", applied, len(raw.get("edits") or []))
        latex, removed = restrict_citations(latex, valid_keys)
        if removed:
            self.logger.warning("Removed citations to unknown keys: %s", ", ".join(sorted(set(removed))))
        latex, dupes = dedupe_floats(latex)
        if dupes:
            self.logger.warning("Removed %d duplicated figure/table environment(s)", dupes)
        latex = inline_tables(latex, self.agent_dir.parent)
        latex, repeated = dedupe_tables(latex)
        for gone, kept in repeated:
            self.logger.warning("Removed table %s: it repeats %s", gone or "(no label)", kept or "(no label)")
        latex, _ = fit_floats(latex)
        return typeset_safe(disable_unused_bibliography(latex))

    # ----- PDF compilation ---------------------------------------------------

    OVERFULL = re.compile(r"Overfull \\hbox \(([\d.]+)pt too wide\) (?:in paragraph at lines|detected at line|in alignment at lines) (\d+)")

    def _compile_pdf(self, tex_path: Path) -> Path | None:
        """Compile the paper the way Overleaf would: the same package (main.tex, references.bib, figures/) in a scratch folder.

        Compiling the manuscript where it sits would not find the figures.  Returns the PDF, copied next to the manuscript, or None
        when there is no LaTeX compiler or the build produced nothing.  The log is searched for boxes wider than their column (a table
        or figure that overlaps its neighbour); they are logged and written to layout_report.json."""
        import io
        import shutil
        import subprocess
        import tempfile
        import zipfile

        from ..utils.overleaf import build_overleaf_zip

        if not shutil.which("pdflatex"):
            self.logger.warning("  No LaTeX compiler available — PDF not generated.")
            return None
        pdf_path = tex_path.with_suffix(".pdf")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            zipfile.ZipFile(io.BytesIO(build_overleaf_zip(tex_path.parent.parent, tex_path.read_text(encoding="utf-8")))).extractall(work)
            steps = [["pdflatex", "-interaction=nonstopmode", "main.tex"], ["bibtex", "main"],
                     ["pdflatex", "-interaction=nonstopmode", "main.tex"], ["pdflatex", "-interaction=nonstopmode", "main.tex"]]
            try:
                for cmd in steps:
                    if shutil.which(cmd[0]):
                        subprocess.run(cmd, capture_output=True, text=True, timeout=180, cwd=work)
            except Exception as exc:
                self.logger.warning("  PDF compilation failed: %s", exc)
            log = (work / "main.log").read_text(errors="replace") if (work / "main.log").exists() else ""
            if (work / "main.pdf").exists():
                shutil.copy(work / "main.pdf", pdf_path)
                self.logger.info("  PDF compiled: %s", pdf_path)
            else:
                self.logger.warning("  The LaTeX build produced no PDF: %s", "; ".join(re.findall(r"^! .*$", log, re.M)[:3]))
            (tex_path.parent / "main.log").write_text(log, encoding="utf-8")
        wide = [{"too_wide_pt": float(w), "line": int(n)} for w, n in self.OVERFULL.findall(log) if float(w) > 5]
        undefined = sorted(set(re.findall(r"Reference `([^']*)' on page", log)) | set(re.findall(r"Citation `([^']*)' on page", log)))
        errors = sorted(set(re.findall(r"^! (.*)$", log, re.M)))
        report = {"latex_errors": errors, "boxes_wider_than_column": wide, "undefined_references": undefined}
        (tex_path.parent / "layout_report.json").write_text(json.dumps(report, indent=2))
        if wide:
            self.logger.warning("  %d box(es) wider than their column by more than 5 pt (a table or figure may overlap): %s", len(wide),
                                ", ".join(f"line {x['line']} (+{x['too_wide_pt']:.0f}pt)" for x in wide[:6]))
        if errors:
            self.logger.warning("  LaTeX reported %d error(s) in the build: %s", len(errors), "; ".join(e[:70] for e in errors[:5]))
        if undefined:
            self.logger.warning("  Undefined references or citations in the build: %s", ", ".join(undefined[:8]))
        return pdf_path if pdf_path.exists() else None
