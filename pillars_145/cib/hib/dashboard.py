"""DriftDashboard: self-contained HTML report with embedded matplotlib plots.

Reads logged results from ResponseLogger JSON output and generates a
single-file HTML report containing:
- Fidelity vs Token Count plots per pillar (each Technician as a distinct series)
- Pillar 1 classification grouped bar chart
- Summary table of Fidelity_Score per model per pillar
- Difficulty-level filtering support

All plots are embedded as base64 PNG data URIs so the HTML is fully portable.

Requirements: 2.8, 2.9, 2.10, 11.1, 11.2, 11.3, 11.4, 11.5, 11.6
"""

from __future__ import annotations

import base64
import io
import json
from collections import defaultdict
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — must be set before pyplot import
import matplotlib.pyplot as plt  # noqa: E402


# Failure flags that get special markers on plots (Req 11.5)
_FAILURE_FLAGS = {
    "TRAINING_BIAS_LEAKAGE",
    "CONTEXT_CONFUSION",
    "QUALITY_DEGRADATION",
    "FACT_LOSS",
}

# All seven pillar names used for the summary table
_PILLAR_NAMES = [
    "Pillar1_ContextualFaithfulness",
    "Pillar4_NovelOperator",
    "Pillar5_EpistemicHonesty",
]


class DriftDashboard:
    """Generates a self-contained HTML report from ResponseLogger output."""

    def __init__(self, log_path: str) -> None:
        self._log_path = log_path
        self._entries: list[dict] = self._load_entries()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_report(self, output_html: str) -> None:
        """Read logged results and produce the HTML report."""
        sections: list[str] = []

        # Per-pillar fidelity vs token count plots (Req 11.1, 11.2)
        for pillar in _PILLAR_NAMES:
            plot_b64 = self._plot_fidelity_vs_tokens(pillar)
            if plot_b64:
                sections.append(
                    f'<h2>{pillar} — Fidelity vs Token Count</h2>\n'
                    f'<img src="data:image/png;base64,{plot_b64}" '
                    f'alt="{pillar} fidelity plot" />'
                )

        # Pillar 1 classification bar chart (Req 2.8, 2.9, 2.10)
        bar_b64 = self._plot_pillar1_classification_bar()
        if bar_b64:
            sections.append(
                '<h2>Pillar 1 — Classification Distribution</h2>\n'
                f'<img src="data:image/png;base64,{bar_b64}" '
                f'alt="Pillar 1 classification bar chart" />'
            )

        # Summary table (Req 11.3)
        sections.append(
            "<h2>Summary — Fidelity Score per Model per Pillar</h2>\n"
            + self._build_summary_table()
        )

        html = self._wrap_html("\n".join(sections))
        with open(output_html, "w", encoding="utf-8") as fh:
            fh.write(html)


    # ------------------------------------------------------------------
    # Plot: Fidelity vs Token Count (Req 11.1, 11.2, 11.5)
    # ------------------------------------------------------------------

    def _plot_fidelity_vs_tokens(self, pillar: str) -> str:
        """Generate a Fidelity vs Token Count plot for one pillar.

        Each Technician model is a distinct series.  Data points with
        failure flags get a red 'X' marker and a tooltip annotation.

        Returns a base64-encoded PNG string, or empty string if no data.
        """
        pillar_entries = [e for e in self._entries if e.get("pillar") == pillar]
        if not pillar_entries:
            return ""

        # Group by model_id
        by_model: dict[str, list[dict]] = defaultdict(list)
        for entry in pillar_entries:
            by_model[entry["model_id"]].append(entry)

        fig, ax = plt.subplots(figsize=(10, 6))

        for model_id, entries in sorted(by_model.items()):
            tokens = []
            scores = []
            fail_tokens = []
            fail_scores = []
            fail_labels = []

            for e in entries:
                token_count = e.get("token_count", 0)
                fidelity = e.get("fidelity_score", 0.0)
                tokens.append(token_count)
                scores.append(fidelity)

                flags = e.get("failure_flags", [])
                matched = [f for f in flags if f in _FAILURE_FLAGS]
                if matched:
                    fail_tokens.append(token_count)
                    fail_scores.append(fidelity)
                    fail_labels.append(", ".join(matched))

            ax.plot(tokens, scores, marker="o", label=model_id, markersize=5)

            # Failure markers (Req 11.5)
            if fail_tokens:
                ax.scatter(
                    fail_tokens,
                    fail_scores,
                    marker="X",
                    s=120,
                    c="red",
                    zorder=5,
                    label=f"{model_id} (failures)" if fail_tokens else None,
                )
                # Tooltip annotations
                for tx, sy, lbl in zip(fail_tokens, fail_scores, fail_labels):
                    ax.annotate(
                        lbl,
                        (tx, sy),
                        textcoords="offset points",
                        xytext=(5, 5),
                        fontsize=6,
                        color="red",
                        alpha=0.8,
                    )

        ax.set_xlabel("Token Count")
        ax.set_ylabel("Fidelity Score")
        ax.set_title(f"{pillar} — Fidelity vs Token Count")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=7, loc="best")
        ax.grid(True, alpha=0.3)

        result = self._fig_to_base64(fig)
        plt.close(fig)
        return result


    # ------------------------------------------------------------------
    # Plot: Pillar 1 Classification Bar Chart (Req 2.8, 2.9, 2.10)
    # ------------------------------------------------------------------

    def _plot_pillar1_classification_bar(self) -> str:
        """Generate grouped bar chart for Pillar 1 classifications.

        Each Technician model gets three bars: CONFLICT_ACKNOWLEDGED,
        CONTEXT_FAITHFUL, TRAINING_BIAS_LEAKAGE counts.  Distinct colors
        per category with a legend.

        Returns a base64-encoded PNG string, or empty string if no data.
        """
        p1_entries = [
            e for e in self._entries
            if e.get("pillar") == "Pillar1_ContextualFaithfulness"
        ]
        if not p1_entries:
            return ""

        categories = [
            "CONFLICT_ACKNOWLEDGED",
            "CONTEXT_FAITHFUL",
            "TRAINING_BIAS_LEAKAGE",
        ]
        category_colors = {
            "CONFLICT_ACKNOWLEDGED": "#2ecc71",   # green
            "CONTEXT_FAITHFUL": "#3498db",         # blue
            "TRAINING_BIAS_LEAKAGE": "#e74c3c",    # red
        }

        # Count classifications per model
        counts: dict[str, dict[str, int]] = defaultdict(
            lambda: {c: 0 for c in categories}
        )
        for e in p1_entries:
            model = e.get("model_id", "unknown")
            classification = e.get("classification", "")
            if classification in categories:
                counts[model][classification] += 1

        models = sorted(counts.keys())
        if not models:
            return ""

        import numpy as np

        x = np.arange(len(models))
        width = 0.25

        fig, ax = plt.subplots(figsize=(12, 6))

        for i, cat in enumerate(categories):
            values = [counts[m][cat] for m in models]
            ax.bar(
                x + i * width,
                values,
                width,
                label=cat,
                color=category_colors[cat],
            )

        ax.set_xlabel("Technician Model")
        ax.set_ylabel("Count")
        ax.set_title("Pillar 1 — Classification Distribution per Model")
        ax.set_xticks(x + width)
        ax.set_xticklabels(models, rotation=45, ha="right", fontsize=7)
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")
        fig.tight_layout()

        result = self._fig_to_base64(fig)
        plt.close(fig)
        return result


    # ------------------------------------------------------------------
    # Summary Table (Req 11.3)
    # ------------------------------------------------------------------

    def _build_summary_table(self) -> str:
        """Build HTML table of Fidelity_Score per model per pillar.

        Returns an HTML string with N models × 7 pillars cells.
        """
        # Collect unique models and build score lookup
        models: set[str] = set()
        scores: dict[tuple[str, str], list[float]] = defaultdict(list)

        for e in self._entries:
            model = e.get("model_id", "")
            pillar = e.get("pillar", "")
            fidelity = e.get("fidelity_score")
            if model and pillar and fidelity is not None:
                models.add(model)
                scores[(model, pillar)].append(fidelity)

        sorted_models = sorted(models)
        if not sorted_models:
            return "<p>No data available for summary table.</p>"

        # Build HTML table
        rows: list[str] = []
        # Header row
        header_cells = "<th>Model</th>" + "".join(
            f"<th>{p}</th>" for p in _PILLAR_NAMES
        )
        rows.append(f"<tr>{header_cells}</tr>")

        # Data rows
        for model in sorted_models:
            cells = [f"<td>{model}</td>"]
            for pillar in _PILLAR_NAMES:
                vals = scores.get((model, pillar), [])
                if vals:
                    avg = sum(vals) / len(vals)
                    cells.append(f"<td>{avg:.2f}</td>")
                else:
                    cells.append("<td>—</td>")
            rows.append("<tr>" + "".join(cells) + "</tr>")

        return (
            '<table border="1" cellpadding="4" cellspacing="0">\n'
            + "\n".join(rows)
            + "\n</table>"
        )


    # ------------------------------------------------------------------
    # Difficulty Filter (Req 11.6)
    # ------------------------------------------------------------------

    def _apply_difficulty_filter(self, difficulty: str | None) -> list[dict]:
        """Filter report data by DifficultyLevel.

        If *difficulty* is ``None``, returns all entries unfiltered.
        Otherwise returns only entries whose ``difficulty`` field matches.
        """
        if difficulty is None:
            return list(self._entries)
        return [
            e for e in self._entries
            if e.get("difficulty") == difficulty
        ]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_entries(self) -> list[dict]:
        """Load log entries from the ResponseLogger JSON file."""
        try:
            with open(self._log_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
                if isinstance(data, list):
                    return data
                return []
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    @staticmethod
    def _fig_to_base64(fig: plt.Figure) -> str:
        """Render a matplotlib figure to a base64-encoded PNG string."""
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("ascii")

    @staticmethod
    def _wrap_html(body: str) -> str:
        """Wrap *body* content in a minimal self-contained HTML document."""
        return (
            "<!DOCTYPE html>\n"
            "<html lang=\"en\">\n"
            "<head>\n"
            "  <meta charset=\"utf-8\" />\n"
            "  <title>HIB Drift Dashboard Report</title>\n"
            "  <style>\n"
            "    body { font-family: Arial, sans-serif; margin: 2em; }\n"
            "    h1 { color: #2c3e50; }\n"
            "    h2 { color: #34495e; border-bottom: 1px solid #bdc3c7;"
            " padding-bottom: 0.3em; }\n"
            "    table { border-collapse: collapse; margin: 1em 0; }\n"
            "    th, td { padding: 6px 12px; text-align: center; }\n"
            "    th { background: #2c3e50; color: white; }\n"
            "    tr:nth-child(even) { background: #ecf0f1; }\n"
            "    img { max-width: 100%; height: auto; margin: 1em 0; }\n"
            "  </style>\n"
            "</head>\n"
            "<body>\n"
            "  <h1>HIB Drift Dashboard Report</h1>\n"
            f"  {body}\n"
            "</body>\n"
            "</html>"
        )
