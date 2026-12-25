"""Step 2 — Plotting Agent.

Takes the visualization plan from the outline and generates
matplotlib-based plots, tables, and diagrams.

Uses the LLM to generate plotting code for each figure, then
executes it to produce PDF/PNG files.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

from ..base_agent import BaseAgent
from ..models import ExperimentResult, GeneratedFigure, PipelineState, VisualizationPlan
from ..utils import diagram
from ..utils.figures import RENDERERS, NoData
from ..utils.metrics import compact_metrics

SYSTEM_PROMPT = """\
You are a scientific visualization expert.  Given a figure specification,
write a COMPLETE, self-contained Python script that uses matplotlib (and
optionally seaborn or numpy) to create the figure.

Rules:
1. The script must save the figure to the path given in the variable
   OUTPUT_PATH (already defined in the preamble).
2. Use publication-quality defaults: tight_layout, appropriate font sizes,
   clean color palettes, gridlines where helpful.
3. If the data source is "placeholder", generate realistic synthetic data
   that illustrates the described pattern.
4. Import everything you need.  Do NOT call plt.show().
5. Return ONLY the Python code — no markdown fences.
6. If the spec includes "Experiment data", plot ONLY those numbers, exactly as
   given.  Never invent, round or extrapolate measured values.
7. Write every number into the script as a literal.  Never read any file (no
   open(), json.load or pandas.read_*) — no data file exists when the script runs.
"""

MAX_ATTEMPTS = 3

SCENARIO_PROMPT = """\
You describe ONE realistic scenario of use of the paper's method as a flow diagram, left to right: who or what provides
the input, where the method runs, what it returns, and who acts on it.  Return ONLY JSON:
{"nodes": [{"id": "n1", "label": "<=6 words", "kind": "data|process|model|eval|output"}],
 "edges": [{"from": "n1", "to": "n2", "label": "<=3 words or empty"}]}
Rules:
1. The method steps must be the models, device and outputs the paper itself uses (given below).  Add only the people and
   systems around them that the application domain needs (for example the person who captures the input and the person
   who reads the result).
2. Show the device only if the text says one is used for deployment.  No accuracy, latency or clinical-benefit claim and
   no number in any label: this is a proposed scenario, not a result.
3. 5 to 9 nodes, one main path, at most one branch; every node on an edge.
   kind: data = input and who provides it, process = preprocessing or the device, model = the model, eval = the check by
   a person or a quality gate, output = what is delivered and to whom.
"""

DIAGRAM_PROMPT = """\
You describe the proposed method of a paper as a flow diagram.  Return ONLY JSON:
{"nodes": [{"id": "n1", "label": "<=6 words", "kind": "data|process|model|eval|output"}],
 "edges": [{"from": "n1", "to": "n2", "label": "<=3 words or empty"}]}
Rules:
1. Use only steps the methodology below states: its data, split, training, models, evaluation, explanation and deployment
   steps.  Never add a step, model, metric or number that the text does not give.
2. 6 to 12 nodes; every node on an edge; the longest path at most 7 steps; branches allowed (one input, several models,
   which then join in evaluation).  Short labels, no sentences.
3. kind: data = datasets and splits, process = preprocessing/export/calibration, model = trained or prompted models,
   eval = metrics, statistics and explanation analysis, output = the results delivered.
"""


class PlottingAgent(BaseAgent):
    name = "PlottingAgent"

    def execute(self, state: PipelineState) -> PipelineState:
        if not state.outline:
            self.logger.warning("No outline — skipping plotting.")
            return state

        figures: list[GeneratedFigure] = []
        for spec in state.outline.visualization_plan:
            fig = self._generate_figure(spec, state)
            if fig:
                figures.append(fig)

        state.figures = figures
        self.logger.info("Generated %d / %d figures", len(figures), len(state.outline.visualization_plan))
        return state

    # ----- per-figure logic --------------------------------------------------

    @staticmethod
    def _experiment_data(spec: VisualizationPlan, state: PipelineState) -> tuple[bool, str]:
        """Return (refers_to_experiments, metrics_json) for a figure spec.

        A figure that names an experiment, or says its data comes from the
        experiments, must be drawn from real results — never synthetic data.
        """
        src = spec.data_source.lower()
        results = state.experiment_output.results if state.experiment_output else []
        named = [r for r in results if r.experiment_id.lower() in src]
        if not named and "experiment" not in src and "benchmark" not in src:
            return False, ""
        chosen = named or results
        data = {r.experiment_id: {"target": r.target, "device": r.device, "metrics": compact_metrics(r.metrics)}
                for r in chosen if r.status == "success" and r.metrics}
        return True, json.dumps(data, indent=2) if data else ""

    def _measured_source(self, spec: VisualizationPlan, state: PipelineState, usable) -> "ExperimentResult | None":
        """The successful experiment a measured figure is drawn from: the one the spec names, else the first that fits.

        A spec that names an experiment is drawn from that one only: if it failed, the figure is skipped rather than
        drawn from another experiment's numbers (the baseline's curves must never come from the augmented model).
        """
        all_results = state.experiment_output.results if state.experiment_output else []
        named_any = [r for r in all_results if r.experiment_id.lower() in spec.data_source.lower()]
        results = [r for r in all_results if r.status == "success" and r.metrics and usable(r.metrics)]
        named = [r for r in results if r in named_any]
        if named_any:
            return (named or [None])[0]
        return (results or [None])[0]

    def _render_measured(self, spec: VisualizationPlan, state: PipelineState) -> GeneratedFigure | None:
        """Confusion matrix, ROC, probe and training-curve figures: drawn by code from the measurements."""
        render, usable = RENDERERS[spec.figure_type]
        src = self._measured_source(spec, state, usable)
        if src is None:
            self.logger.warning("Figure %s (%s) has no measurements to draw from — skipped.", spec.figure_id, spec.figure_type)
            return None
        out_path = self.agent_dir / f"{spec.figure_id}.pdf"
        try:
            render(src.metrics, out_path)
        except NoData as exc:
            self.logger.warning("Figure %s skipped: %s", spec.figure_id, exc)
            return None
        return GeneratedFigure(figure_id=spec.figure_id, file_path=out_path, caption=spec.description,
                               label=f"fig:{spec.figure_id}")

    # figure_type -> the image the experiment's own script rendered, which is used as it is
    ARTIFACT_FIGURES = {"morphology_examples": "probe_examples.png", "dataset_stats": "dataset_stats.png",
                        "augmentation_examples": "augmentation_examples.png",
                        "seg_comparison": "seg_comparison.png", "seg_examples": "seg_examples.png",
                        "data_profile": "dataset_profile.png", "data_samples": "dataset_samples.png", "xai_maps": "xai_maps.png",
                        "dataset_audit": "dataset_audit.png", "pose_audit": "pose_audit.png", "pose_benchmark": "pose_benchmark.png"}  # statistics only: no photograph is ever drawn

    def _copy_artifact_figure(self, spec: VisualizationPlan, state: PipelineState) -> GeneratedFigure | None:
        """Copy the image an experiment rendered (probe montage, dataset statistics, augmentation examples)."""
        wanted = self.ARTIFACT_FIGURES[spec.figure_type]
        results = [r for r in (state.experiment_output.results if state.experiment_output else []) if r.status == "success"]
        named = [r for r in results if r.experiment_id.lower() in spec.data_source.lower()]
        for r in named or results:
            for art in r.artifacts:
                if art.name == wanted and art.exists():
                    out_path = self.agent_dir / f"{spec.figure_id}.png"
                    shutil.copy(art, out_path)
                    return GeneratedFigure(figure_id=spec.figure_id, file_path=out_path, caption=spec.description,
                                           label=f"fig:{spec.figure_id}")
        self.logger.warning("Figure %s skipped: no %s from a successful experiment.", spec.figure_id, wanted)
        return None

    def _render_pipeline(self, spec: VisualizationPlan, state: PipelineState, prompt: str = DIAGRAM_PROMPT) -> GeneratedFigure | None:
        """A flow diagram (methodology, or a scenario of use): the model lists the steps and arrows, code draws the PDF and a draw.io file."""
        idea = state.inputs.idea
        text = "\n".join(p for p in (f"Title: {idea.title}", f"Methodology: {idea.methodology_sketch}", f"Figure: {spec.description}") if p)
        exp = state.inputs.experiment_requirements
        if exp and exp.models:
            text += "\nModels: " + ", ".join(exp.models)
        if exp and exp.dataset and exp.dataset.id:
            text += f"\nDataset: {exp.dataset.id} (domain {exp.dataset.domain})"
        if exp:
            text += "\nDeployment device: " + (f"Jetson Orin Nano (edge)" if exp.jetson.host else "none stated")
        if state.inputs.idea.abstract_draft:
            text += f"\nAbstract: {state.inputs.idea.abstract_draft[:1200]}"
        error = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                clean = diagram.validate(self._prompt_json(prompt, text + (f"\nYour previous spec was rejected: {error}\n" if error else ""), max_tokens=2048))
                break
            except (diagram.BadSpec, ValueError, AttributeError) as exc:  # BadSpec, or JSON the model could not produce
                error = str(exc)[:300]
                self.logger.warning("Figure %s spec rejected (attempt %d/%d): %s", spec.figure_id, attempt, MAX_ATTEMPTS, error)
        else:
            return None
        out_path = self.agent_dir / f"{spec.figure_id}.pdf"
        diagram.render_pdf(clean, out_path)
        (self.agent_dir / f"{spec.figure_id}.drawio").write_text(diagram.to_drawio(clean), encoding="utf-8")
        (self.agent_dir / f"{spec.figure_id}.diagram.json").write_text(json.dumps(clean, indent=2), encoding="utf-8")
        return GeneratedFigure(figure_id=spec.figure_id, file_path=out_path, caption=spec.description, label=f"fig:{spec.figure_id}")

    def _generate_figure(self, spec: VisualizationPlan, state: PipelineState) -> GeneratedFigure | None:
        if spec.figure_type == "pipeline_diagram":
            return self._render_pipeline(spec, state)
        if spec.figure_type == "usage_scenario":
            return self._render_pipeline(spec, state, SCENARIO_PROMPT)
        if spec.figure_type in RENDERERS:
            return self._render_measured(spec, state)
        if spec.figure_type in self.ARTIFACT_FIGURES:
            return self._copy_artifact_figure(spec, state)
        out_path = self.agent_dir / f"{spec.figure_id}.pdf"
        uses_results, results_json = self._experiment_data(spec, state)
        if uses_results and not results_json:
            self.logger.warning("Figure %s needs experiment results, none succeeded — skipped.", spec.figure_id)
            return None

        user_msg = (
            f"Figure ID: {spec.figure_id}\n"
            f"Type: {spec.figure_type}\n"
            f"Description: {spec.description}\n"
            f"Data source: {spec.data_source or 'placeholder'}\n"
            f"Section: {spec.placement_section}\n\n"
            f"OUTPUT_PATH = \"{out_path}\"\n"
        )
        if results_json:
            user_msg += f"\nExperiment data (use exactly this):\n{results_json}\n"

        script_path = self.agent_dir / f"{spec.figure_id}_plot.py"
        error = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            msg = user_msg
            if error:
                msg += f"\nYour previous script failed with this error; fix it:\n{error[-1500:]}\n"
            code = self._strip_fences(self._prompt(SYSTEM_PROMPT, msg, max_tokens=4096))
            script_path.write_text(f'OUTPUT_PATH = "{out_path}"\n\n' + code, encoding="utf-8")
            try:
                subprocess.run(
                    [sys.executable, "-I", str(script_path)],
                    capture_output=True, text=True, timeout=60, check=True,
                )
                break
            except subprocess.CalledProcessError as exc:
                error = exc.stderr or str(exc)
            except subprocess.TimeoutExpired as exc:
                error = str(exc)
            self.logger.warning("Figure %s script failed (attempt %d/%d): %s",
                                spec.figure_id, attempt, MAX_ATTEMPTS, error.strip().splitlines()[-1] if error.strip() else "")
        else:
            return None

        if not out_path.exists():
            self.logger.warning("Figure %s file not created", spec.figure_id)
            return None

        return GeneratedFigure(
            figure_id=spec.figure_id,
            file_path=out_path,
            caption=spec.description,
            label=f"fig:{spec.figure_id}",
        )

    @staticmethod
    def _strip_fences(code: str) -> str:
        lines = code.strip().splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines)
