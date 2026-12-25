"""The dashboard starts with and without the backtest outputs."""

import json
import shutil
import subprocess
import sys

import pytest

BACKTEST_OUTPUTS = [
    "backtest_predictions.csv",
    "backtest_metrics.csv",
    "forecast_ranges.csv",
    "model_selection.json",
]

# A separate process, so the copied modules are imported and not the
# project's own.
# Controls are found by position and results compared as a whole, so the
# test does not depend on labels, layout or number formats.
RUN_DASHBOARD = """
import json, sys
from streamlit.testing.v1 import AppTest

CONTROLS = {"slider", "select_slider", "radio", "selectbox"}
exceptions = []

def run(step, element):
    element.run()
    exceptions.extend(f"{step}: {e.value}" for e in app.exception)

def shown():
    return [
        str(node.proto) for node in app.main
        if node.type not in CONTROLS and getattr(node, "proto", None)
    ]

app = AppTest.from_file(sys.argv[1], default_timeout=60)
run("start", app)
start = shown()
run("rerun", app)
stable = shown() == start

# The sliders outside the sidebar are the what-if sliders.
effects = []
for i in range(len(app.main.slider)):
    before = app.main.slider[i].value
    run(f"what-if slider {i}", app.main.slider[i].set_value(
        app.main.slider[i].max
    ))
    effects.append(shown() != start)
    run(f"reset {i}", app.main.slider[i].set_value(before))

for i in range(len(app.sidebar.slider)):
    run("longest forecast", app.sidebar.slider[i].set_value(
        app.sidebar.slider[i].max
    ))

for i in range(len(app.sidebar.radio)):
    run("other forecast type", app.sidebar.radio[i].set_value(
        app.sidebar.radio[i].options[-1]
    ))

print(json.dumps({
    "exceptions": exceptions,
    "elements": len(start),
    "stable": stable,
    "effects": effects,
}))
"""


@pytest.fixture
def project_copy(root, tmp_path):
    """The app and its data, without the saved model files."""
    copy = tmp_path / "project"
    (copy / "outputs").mkdir(parents=True)
    (copy / "models").mkdir()

    for script in root.glob("*.py"):
        shutil.copy(script, copy)

    shutil.copytree(root / "data", copy / "data")
    shutil.copytree(root / "frontend", copy / "frontend")
    shutil.copy(root / "models/best_xgb_params.json", copy / "models")

    return copy


def run_dashboard(folder) -> dict:
    result = subprocess.run(
        [sys.executable, "-c", RUN_DASHBOARD, str(folder / "app.py")],
        cwd=folder,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
    )
    assert result.returncode == 0, result.stderr[-3000:]

    outcome = json.loads(result.stdout.splitlines()[-1])

    assert outcome["exceptions"] == []
    assert outcome["elements"] > 0

    return outcome


def test_dashboard_works_with_the_backtest_outputs(root, project_copy):
    for name in BACKTEST_OUTPUTS:
        shutil.copy(root / "outputs" / name, project_copy / "outputs")

    outcome = run_dashboard(project_copy)

    # Unchanged controls show the same page, so a difference after moving
    # a slider comes from that slider.
    assert outcome["stable"]
    assert len(outcome["effects"]) >= 2
    assert all(outcome["effects"])


def test_dashboard_works_without_the_backtest_outputs(project_copy):
    run_dashboard(project_copy)
