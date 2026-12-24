"""Forecast ranges, and the rule that the holdout is run only once."""

import json

import numpy as np
import pandas as pd
import pytest

import backtest


def predictions_with_misses(misses_by_horizon) -> pd.DataFrame:
    """One row per origin, where actual = 100 * exp(miss)."""
    return pd.concat(
        pd.DataFrame(
            {
                "model": "m",
                "horizon": horizon,
                "predicted": 100.0,
                "actual": 100.0 * np.exp(misses),
            }
        )
        for horizon, misses in misses_by_horizon.items()
    )


def test_ranges_match_a_hand_computed_example():
    # Nine origins at 80%: rank (9 + 1) * 0.8 = 8, the 8th smallest miss.
    week_1 = [0.05, -0.01, 0.02, -0.08, 0.03, 0.09, -0.04, 0.06, -0.07]
    week_2 = [miss / 2 for miss in week_1]
    week_3 = [miss * 2 for miss in week_1]

    ranges = backtest.horizon_ranges(
        predictions_with_misses({1: week_1, 2: week_2, 3: week_3}), "m"
    )

    assert ranges["horizon"].tolist() == [1, 2, 3]
    assert ranges["n_origins"].tolist() == [9, 9, 9]
    # Week 2 alone would give 0.04, but a range never narrows with distance.
    assert ranges["log_halfwidth"].tolist() == pytest.approx([0.08, 0.08, 0.16])


def test_typical_error_is_the_average_percentage_error():
    predictions = pd.DataFrame(
        {
            "model": "m",
            "horizon": 1,
            "predicted": 100.0,
            "actual": [100.0, 80.0, 125.0, 200.0],
        }
    )

    ranges = backtest.horizon_ranges(predictions, "m")

    # 0%, 25%, 20% and 50%.
    assert ranges["typical_error_pct"].tolist() == pytest.approx([23.75])


def test_too_few_origins_are_refused():
    three = predictions_with_misses({1: [0.01, 0.02, 0.03]})
    four = predictions_with_misses({1: [0.01, 0.02, 0.03, 0.04]})

    with pytest.raises(ValueError, match="too few"):
        backtest.horizon_ranges(three, "m")

    # Four is the smallest number that supports an 80% range.
    widths = backtest.horizon_ranges(four, "m")["log_halfwidth"]
    assert widths.tolist() == pytest.approx([0.04])


@pytest.fixture
def stubbed_backtest(tmp_path, monkeypatch):
    """Backtest in a temporary folder, with instant models on made-up data."""
    pd.DataFrame(
        {
            "week": pd.date_range("2022-01-03", periods=208, freq="7D"),
            "weekly_revenue": 1000.0 + 10 * np.arange(208),
        }
    ).to_csv(tmp_path / "weekly.csv", index=False)

    def perfect_until_the_holdout(weekly, horizon):
        last = weekly["weekly_revenue"].iloc[-1]
        if len(weekly) >= min(backtest.HOLDOUT_ORIGINS):
            return np.full(horizon, last * 3)
        return last + 10 * np.arange(1, horizon + 1)

    models = {name: backtest.MODELS[name] for name in backtest.BASELINES}
    models["stub"] = perfect_until_the_holdout

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(backtest, "INPUT_FILE", str(tmp_path / "weekly.csv"))
    monkeypatch.setattr(backtest, "OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setattr(backtest, "MODELS", models)
    monkeypatch.setattr(backtest, "MAX_WORKERS", 1)

    # main() sets these; monkeypatch puts the old values back afterwards.
    for variable in backtest.THREAD_VARIABLES:
        monkeypatch.setenv(variable, "1")

    def run(*arguments):
        monkeypatch.setattr("sys.argv", ["backtest.py", *arguments])
        backtest.main()

    return run, tmp_path / "outputs"


def read_all(folder):
    return {path.name: path.read_bytes() for path in folder.iterdir()}


def test_holdout_runs_once_and_never_changes_the_choice(stubbed_backtest):
    run, outputs = stubbed_backtest

    run()
    frozen = json.loads((outputs / "model_selection.json").read_text())
    assert frozen["selected_model"] == "stub"
    assert frozen["holdout_run_at"] is None

    run("--final")
    final = json.loads((outputs / "model_selection.json").read_text())
    assert final["holdout_run_at"] is not None
    # The stub fails on the holdout, but it was chosen on development.
    assert final["selected_model"] == "stub"
    assert final["beats_baseline_holdout"] is False
    saved = read_all(outputs)

    with pytest.raises(SystemExit, match="already run"):
        run("--final")
    assert read_all(outputs) == saved

    # A later development run must not reset the lock.
    run()
    assert read_all(outputs) == saved


def test_final_is_refused_before_a_model_is_chosen(stubbed_backtest):
    run, outputs = stubbed_backtest

    with pytest.raises(SystemExit, match="Run python backtest.py first"):
        run("--final")

    assert not outputs.exists()
