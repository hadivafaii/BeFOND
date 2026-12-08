"""Recovery and portable export for public experiment tools."""

import json
from pathlib import Path

import pytest

from befond.checkpoints import load_checkpoint
from befond.config import write_config
from befond.training import train
from experiments.sweep import run, trials


def test_sweep_resumes_and_skips_completed_trials(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "examples/toy.json").read_text())
    config["train"].update(train_steps=3, chkpt_freq=1, log_freq=1, eval_freq=0)
    write_config(tmp_path / "base.json", config)
    spec = tmp_path / "grid.json"
    spec.write_text(json.dumps({"config": "base.json", "grid": {"model.seed": [3]}}))
    grid = list(trials(spec))
    key, recipe = grid[0]
    outputs = tmp_path / "outputs"
    folder = outputs / key
    start = {**recipe, "train": {**recipe["train"], "stop_after_updates": 1}}
    train(start, folder)
    run(grid, ["cpu"], outputs, min_free_gib=0., wait_seconds=0.05)
    _, saved = load_checkpoint(folder / "checkpoint.pt")
    assert saved["step"] == 3
    assert [r["step"] for r in map(json.loads, (folder / "metrics.jsonl").read_text().splitlines())] == [1, 2, 3]
    stamp = (folder / "train.log").stat().st_mtime_ns
    run(grid, ["cpu"], outputs, min_free_gib=0., wait_seconds=0.05)
    assert (folder / "train.log").stat().st_mtime_ns == stamp


def test_explorer_exports_native_training_history():
    pytest.importorskip("plotly")
    from experiments.explorer.export import render_html

    path = "team/project/run0"
    snapshot = {"runs": [{"path": path, "id": "run0", "name": "run 0",
                          "config": {"train": {"lr": 0.01}}}],
                "histories": {path: [{"_step": 1, "free_energy": 2.0}]}, "evaluations": []}
    html = render_html(snapshot)
    assert '"free_energy":2.0' in html and '"comparison":' in html
    assert 'src="/app.js"' not in html and 'src="/plotly.min.js"' not in html
