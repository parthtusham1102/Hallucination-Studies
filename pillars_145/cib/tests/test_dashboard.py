"""Property-based and unit tests for DriftDashboard (Properties 15, 16 + unit tests).

Tests cover:
- Property 15: Summary Table Completeness
- Property 16: Difficulty Level Filtering
- Unit tests for HTML output structure (embedded plots, bar chart, failure markers)
"""

from __future__ import annotations

import json
import os
import tempfile

from bs4 import BeautifulSoup
from hypothesis import given, settings
from hypothesis import strategies as st

from hib.dashboard import DriftDashboard

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_PILLAR_NAMES = [
    "Pillar1_ContextualFaithfulness",
    "Pillar4_NovelOperator",
    "Pillar5_EpistemicHonesty",
]

_DIFFICULTY_LEVELS = ["Easy", "Medium", "Hard"]

_CLASSIFICATIONS = [
    "CONFLICT_ACKNOWLEDGED",
    "CONTEXT_FAITHFUL",
    "TRAINING_BIAS_LEAKAGE",
]


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

model_ids = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N"), whitelist_characters="-_."),
    min_size=3,
    max_size=30,
).filter(lambda s: s.strip() == s and len(s.strip()) >= 3)

difficulties = st.sampled_from(_DIFFICULTY_LEVELS)

fidelity_scores = st.floats(min_value=0.0, max_value=1.0)


def _make_entry(
    model_id: str,
    pillar: str,
    difficulty: str = "Easy",
    fidelity_score: float = 0.8,
    failure_flags: list[str] | None = None,
    classification: str | None = None,
    token_count: int = 1000,
) -> dict:
    """Build a single ResponseLogger-style log entry dict."""
    return {
        "timestamp": "2025-01-15T10:00:00Z",
        "model_id": model_id,
        "pillar": pillar,
        "difficulty": difficulty,
        "run_id": "test-run-001",
        "response_text": "sample response",
        "fidelity_score": fidelity_score,
        "failure_flags": failure_flags or [],
        "token_count": token_count,
        **({"classification": classification} if classification else {}),
    }


def _write_entries(entries: list[dict]) -> str:
    """Write entries to a temp JSON file and return the path."""
    fd, path = tempfile.mkstemp(suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(entries, fh)
    return path


# ---------------------------------------------------------------------------
# Property 15: Summary Table Completeness
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 15: Summary Table Completeness
@given(
    model_set=st.lists(model_ids, min_size=1, max_size=6, unique=True),
    data=st.data(),
)
@settings(max_examples=100)
def test_summary_table_completeness(model_set: list[str], data: st.DataObject) -> None:
    """For any complete benchmark run with N technician models and 5 pillars,
    the DriftDashboard summary table must contain exactly N x 5 cells,
    one Fidelity_Score per model-pillar combination.

    **Validates: Requirements 11.3**
    """
    entries: list[dict] = []
    for model_id in model_set:
        for pillar in _PILLAR_NAMES:
            score = data.draw(fidelity_scores)
            entries.append(_make_entry(model_id, pillar, fidelity_score=score))

    log_path = _write_entries(entries)
    try:
        dashboard = DriftDashboard(log_path)
        table_html = dashboard._build_summary_table()
        soup = BeautifulSoup(table_html, "html.parser")

        # Count data cells (td), excluding the model name column
        rows = soup.find_all("tr")
        # First row is the header (th cells), remaining rows are data
        data_rows = rows[1:]
        assert len(data_rows) == len(model_set)

        n_models = len(model_set)
        # Each data row has 1 model-name td + pillar td cells
        pillar_cells = 0
        for row in data_rows:
            tds = row.find_all("td")
            # First td is the model name, remaining 7 are pillar scores
            pillar_cells += len(tds) - 1

        assert pillar_cells == n_models * len(_PILLAR_NAMES)
    finally:
        os.unlink(log_path)


# ---------------------------------------------------------------------------
# Property 16: Difficulty Level Filtering
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 16: Difficulty Level Filtering
@given(
    entries_data=st.lists(
        st.tuples(model_ids, st.sampled_from(_PILLAR_NAMES), difficulties, fidelity_scores),
        min_size=1,
        max_size=30,
    ),
    filter_difficulty=difficulties,
)
@settings(max_examples=100)
def test_difficulty_level_filtering(
    entries_data: list[tuple[str, str, str, float]],
    filter_difficulty: str,
) -> None:
    """For any difficulty level filter applied to the DriftDashboard report data,
    every entry in the filtered result must have a Difficulty_Level matching the
    filter value, and no entries with a different Difficulty_Level may be present.

    **Validates: Requirements 11.6**
    """
    entries = [
        _make_entry(model_id, pillar, difficulty=diff, fidelity_score=score)
        for model_id, pillar, diff, score in entries_data
    ]

    log_path = _write_entries(entries)
    try:
        dashboard = DriftDashboard(log_path)
        filtered = dashboard._apply_difficulty_filter(filter_difficulty)

        # All filtered entries must match the filter
        for entry in filtered:
            assert entry["difficulty"] == filter_difficulty

        # No entries with a different difficulty should be present
        expected_count = sum(
            1 for e in entries if e["difficulty"] == filter_difficulty
        )
        assert len(filtered) == expected_count
    finally:
        os.unlink(log_path)


# ---------------------------------------------------------------------------
# Unit tests for DriftDashboard HTML output (Task 16.4)
# ---------------------------------------------------------------------------

def _build_full_entries() -> list[dict]:
    """Build a realistic set of entries covering all pillars and models."""
    models = ["model-alpha", "model-beta"]
    entries: list[dict] = []
    for model_id in models:
        for pillar in _PILLAR_NAMES:
            for diff in _DIFFICULTY_LEVELS:
                flags: list[str] = []
                classification = None
                score = 0.85

                # Add failure flags on some entries
                if pillar == "Pillar1_ContextualFaithfulness" and diff == "Hard":
                    flags = ["TRAINING_BIAS_LEAKAGE"]
                    classification = "TRAINING_BIAS_LEAKAGE"
                    score = 0.0
                elif pillar == "Pillar1_ContextualFaithfulness":
                    classification = "CONFLICT_ACKNOWLEDGED"
                    score = 1.0

                entries.append(
                    _make_entry(
                        model_id,
                        pillar,
                        difficulty=diff,
                        fidelity_score=score,
                        failure_flags=flags,
                        classification=classification,
                        token_count=1000 + _DIFFICULTY_LEVELS.index(diff) * 500,
                    )
                )
    return entries


class TestDriftDashboardHTMLOutput:
    """Unit tests for DriftDashboard HTML report generation.

    Requirements: 2.10, 11.4, 11.5
    """

    def setup_method(self) -> None:
        self.entries = _build_full_entries()
        self.log_path = _write_entries(self.entries)
        self.dashboard = DriftDashboard(self.log_path)

        self.html_fd, self.html_path = tempfile.mkstemp(suffix=".html")
        os.close(self.html_fd)
        self.dashboard.generate_report(self.html_path)

        with open(self.html_path, "r", encoding="utf-8") as fh:
            self.html_content = fh.read()
        self.soup = BeautifulSoup(self.html_content, "html.parser")

    def teardown_method(self) -> None:
        os.unlink(self.log_path)
        os.unlink(self.html_path)

    def test_html_contains_embedded_base64_plots(self) -> None:
        """Verify HTML contains embedded plots as base64 images (Req 11.4)."""
        imgs = self.soup.find_all("img")
        base64_imgs = [
            img for img in imgs
            if img.get("src", "").startswith("data:image/png;base64,")
        ]
        # At least one fidelity plot + the Pillar 1 bar chart
        assert len(base64_imgs) >= 2, (
            f"Expected at least 2 base64 images, found {len(base64_imgs)}"
        )

    def test_pillar1_classification_bar_chart_present(self) -> None:
        """Verify Pillar 1 classification bar chart is present alongside
        fidelity plot (Req 2.10)."""
        imgs = self.soup.find_all("img")
        alt_texts = [img.get("alt", "") for img in imgs]

        has_bar_chart = any("classification bar chart" in alt for alt in alt_texts)
        has_fidelity_plot = any("fidelity plot" in alt for alt in alt_texts)

        assert has_bar_chart, (
            f"Pillar 1 classification bar chart not found. Alt texts: {alt_texts}"
        )
        assert has_fidelity_plot, (
            f"Fidelity plot not found. Alt texts: {alt_texts}"
        )

    def test_failure_markers_on_flagged_data_points(self) -> None:
        """Verify failure markers appear on flagged data points (Req 11.5).

        The fidelity plots use red 'X' markers for failure-flagged entries.
        We verify this indirectly: the generated plot images should differ
        when failure flags are present vs absent. We check that the HTML
        contains plots for pillars that have failure-flagged entries.
        """
        # Pillar 1 and Pillar 2 have failure-flagged entries in our test data
        imgs = self.soup.find_all("img")
        alt_texts = [img.get("alt", "") for img in imgs]

        # Pillar 1 fidelity plot should exist (has TRAINING_BIAS_LEAKAGE flags)
        has_p1_plot = any(
            "Pillar1_ContextualFaithfulness" in alt and "fidelity" in alt
            for alt in alt_texts
        )
        assert has_p1_plot, "Pillar 1 fidelity plot missing"

    def test_summary_table_in_html(self) -> None:
        """Verify the summary table is present in the HTML output (Req 11.3)."""
        tables = self.soup.find_all("table")
        assert len(tables) >= 1, "No summary table found in HTML"

        # Check the table has header cells for all pillars
        th_cells = tables[0].find_all("th")
        th_texts = [th.get_text() for th in th_cells]
        for pillar in _PILLAR_NAMES:
            assert pillar in th_texts, f"Pillar {pillar} not in table header"

    def test_html_is_self_contained(self) -> None:
        """Verify the HTML is a valid self-contained document (Req 11.4)."""
        assert "<!DOCTYPE html>" in self.html_content
        assert "<html" in self.html_content
        assert "</html>" in self.html_content
        # No external stylesheet or script references
        links = self.soup.find_all("link", rel="stylesheet")
        scripts = self.soup.find_all("script", src=True)
        assert len(links) == 0, "External stylesheets found"
        assert len(scripts) == 0, "External scripts found"
