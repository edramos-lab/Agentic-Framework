"""Catch method claims the experiments never made.

The writer fills gaps with plausible details (a LoRA fine-tuning that was never run, augmentations that were never applied, a metric
that was never computed).  The experiment results hold what was done; a risky claim that appears in the manuscript but nowhere in
them is removed here, sentence by sentence, and reported.
"""

from __future__ import annotations

import json
import re

# claim -> pattern; each is a method detail a paper states as fact and a reviewer would check against the code
RISKY = {
    "LoRA / low-rank fine-tuning": r"\bLoRA\b|low-rank adaptation",
    "rotation augmentation": r"random(?:ly)? rotat|rotations?\b",
    "zoom / scale augmentation": r"random(?:ly)? (?:zoom|scal)|\bzoom(?:ing)? (?:augmentation|in)\b|\bzoom\b",
    "pixel accuracy": r"pixel accuracy",
    "cross-validation": r"k-?fold|cross-?validat",
    "dropout": r"\bdropout\b",
    "ensembling": r"\bensembl",
    "test-time augmentation": r"test-time augmentation|\bTTA\b",
    "learning-rate schedule": r"cosine (?:annealing|schedule|decay)|learning[- ]rate (?:schedule|decay)|warm-?up",
    "hyperparameter search": r"grid search|random search|hyperparameter (?:search|tuning|optimi[sz]ation)|bayesian optimi",
}
_COMMANDS = re.compile(r"^\s*\\(?:begin|end|caption|label|section|subsection|includegraphics|centering|bibliograph)")


def _without_not_done(metrics: dict) -> dict:
    """The results minus the list of things that were NOT done: naming LoRA there must not make a LoRA claim look supported."""
    facts = metrics.get("method_facts")
    if isinstance(facts, dict) and "not_done" in facts:
        return {**metrics, "method_facts": {k: v for k, v in facts.items() if k != "not_done"}}
    return metrics


def audit_claims(latex: str, results: list) -> tuple[str, list[dict]]:
    """Remove the sentences that state a RISKY claim no experiment result mentions; returns the source and what was removed."""
    evidence = " ".join(json.dumps(_without_not_done(r.metrics), default=str) for r in results if getattr(r, "metrics", None))
    removed: list[dict] = []
    lines = latex.split("\n")
    for i, line in enumerate(lines):
        if not line.strip() or line.lstrip().startswith("%") or _COMMANDS.match(line):
            continue
        sentences = re.split(r"(?<=[.!?])\s+", line)
        kept = []
        for sent in sentences:
            hit = next((n for n, pat in RISKY.items() if re.search(pat, sent, re.I) and not re.search(pat, evidence, re.I)), None)
            if hit:
                removed.append({"claim": hit, "sentence": sent.strip()[:300]})
            else:
                kept.append(sent)
        lines[i] = " ".join(kept)
    return "\n".join(lines), removed


# ----- numbers that are not in the results ----------------------------------------------------------------------------

_UNITS = {"ms": (r"ms", ("ms",)), "FPS": (r"FPS", ("fps",)), "MB": (r"MB", ("mb",))}  # unit -> (text after the number, result keys)


def _collect(obj, keys: tuple[str, ...], out: list[float]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and any(k.lower().endswith(x) or k.lower().endswith("_" + x) for x in keys):
                out.append(float(v))
            else:
                _collect(v, keys, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect(v, keys, out)


def fix_numbers(latex: str, results: list, tolerance: float = 0.025) -> tuple[str, list[dict]]:
    """Correct a latency, throughput or size the text states with one decimal when it is not in the results but is within
    `tolerance` of exactly one value that is (31.9 ms where the results say 31.4): a mistyped copy of a result.  Numbers without a
    decimal (thresholds such as "30 ms") and numbers that match nothing are left alone.  Returns the source and what changed."""
    fixed: list[dict] = []
    ms_known: list[float] = []
    fps_known: list[float] = []
    for r in results:
        _collect(getattr(r, "metrics", None) or {}, ("ms",), ms_known)
        _collect(getattr(r, "metrics", None) or {}, ("fps",), fps_known)

    def pair(m: re.Match) -> str:
        """"X ms ... Y FPS": at batch 1 the throughput is 1000 / latency, so a latency that matches no measured latency but
        whose FPS is a measured one is the FPS typed twice (31.9 ms and 31.9 FPS): the latency is 1000 / FPS."""
        ms, fps = float(m.group(1)), float(m.group(3))
        if not fps_known or not any(abs(fps - k) < 0.06 for k in fps_known) or any(abs(ms - k) < 0.06 for k in ms_known):
            return m.group(0)
        implied = 1000.0 / fps
        if abs(implied - ms) <= 0.15:  # a latency and a throughput that agree to the printed precision
            return m.group(0)
        snap = min((k for k in ms_known if abs(k - implied) <= 0.2), key=lambda k: abs(k - implied), default=implied)  # the measured latency
        new = f"{snap:.{len(m.group(1).split('.')[1])}f}"
        fixed.append({"unit": "ms", "was": m.group(1), "now": new, "because": f"{m.group(3)} FPS is {implied:.1f} ms per image"})
        return new + m.group(0)[len(m.group(1)):]

    latex = re.sub(r"(?<![\d.])(\d+\.\d+)(~?\s?ms\b[^.;\n]{0,30}?)(\d+\.\d+)(~?\s?FPS\b)", pair, latex, flags=re.I)
    for unit, (after, keys) in _UNITS.items():
        known: list[float] = []
        for r in results:
            _collect(getattr(r, "metrics", None) or {}, keys, known)
        known = sorted(set(known))
        if not known:
            continue

        def sub(m: re.Match) -> str:
            text = m.group(1)
            if "." not in text:
                return m.group(0)
            x = float(text)
            if any(abs(x - k) < 0.05 + 1e-9 for k in known):
                return m.group(0)
            near = sorted((abs(x - k) / max(k, 1e-9), k) for k in known)
            if near[0][0] > tolerance or (len(near) > 1 and near[1][0] < 2 * near[0][0]):
                return m.group(0)
            new = f"{near[0][1]:.{len(text.split('.')[1])}f}"
            fixed.append({"unit": unit, "was": text, "now": new})
            return new + m.group(2)

        latex = re.sub(r"(?<![\d.])(\d+\.\d+)(~?\\?,?\s?" + after + r"\b)", sub, latex)
    return latex, fixed


# ----- text taken from the writing samples ----------------------------------------------------------------------------

def drop_copied(latex: str, sample: str, evidence: str, n: int = 9) -> tuple[str, list[dict]]:
    """Remove the sentences that carry the content of the author's writing samples instead of their voice.

    The samples are there for style.  A sentence is removed when it repeats `n` consecutive words of the sample, or names a dataset-like
    identifier of the sample (ALL_IDB1: capitals with an underscore or digits) that nothing the paper was given (`evidence`: the idea, the
    results, the bibliography) mentions.  Returns the source and what was removed."""
    words = lambda t: re.findall(r"[a-z0-9']+", t.lower())
    sample_words = words(sample)
    shingles = {tuple(sample_words[i:i + n]) for i in range(len(sample_words) - n + 1)}
    flat = lambda t: t.replace("\\", "").lower()
    terms = {t.replace("\\", "") for t in re.findall(r"\b[A-Z][A-Za-z]*\\?_[A-Za-z0-9]+\b|\b[A-Z]{2,}[0-9]+\b", sample)}
    foreign = [t for t in terms if flat(t) not in flat(evidence)]
    removed: list[dict] = []
    lines = latex.split("\n")
    for i, line in enumerate(lines):
        if not line.strip() or line.lstrip().startswith("%") or _COMMANDS.match(line):
            continue
        kept = []
        for sent in re.split(r"(?<=[.!?])\\s+".replace("\\\\", "\\"), line):
            w = words(sent)
            copied = any(tuple(w[j:j + n]) in shingles for j in range(len(w) - n + 1))
            named = next((t for t in foreign if t.lower() in flat(sent)), None)
            if copied or named:
                removed.append({"claim": "copied from the writing samples" if copied else f"names {named}, which the paper was never given",
                                "sentence": sent.strip()[:300]})
            else:
                kept.append(sent)
        lines[i] = " ".join(kept)
    return "\n".join(lines), removed


def drop_style_leaks(latex: str, state, samples_path) -> tuple[str, list[dict]]:
    """drop_copied for a pipeline state: the sample file against everything the paper was legitimately given."""
    from pathlib import Path

    if not samples_path or not Path(samples_path).is_file():
        return latex, []
    idea = state.inputs.idea
    evidence = " ".join([idea.title, idea.abstract_draft, idea.methodology_sketch, *idea.research_questions, *idea.contributions])
    if state.experiment_output:
        evidence += " " + " ".join(json.dumps(r.metrics, default=str) for r in state.experiment_output.results if getattr(r, "metrics", None))
    if state.literature and getattr(state.literature, "bib_file_path", None) and Path(state.literature.bib_file_path).is_file():
        evidence += " " + Path(state.literature.bib_file_path).read_text(encoding="utf-8")
    return drop_copied(latex, Path(samples_path).read_text(encoding="utf-8"), evidence)
