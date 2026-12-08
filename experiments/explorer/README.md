# BeFOND Explorer

Compare W&B training curves, checkpoint evaluations, and hyperparameters across runs. Select inference depths in the browser or export a self-contained interactive HTML file.

```bash
python -m pip install -e '.[explorer]'
python -m experiments.explorer serve
```

Enter your W&B `entity/project` and browse runs, or paste full run URLs. The server defaults to localhost and uses your local W&B login. Evaluation runs can identify their training run through a `source_run` field containing its W&B path. The browser searches the corresponding `<project>_eval` project by default. Choose evaluation projects in the sidebar to override that choice.

```bash
python -m experiments.explorer export ENTITY/PROJECT/RUN_ID --output comparison.html
python -m experiments.explorer export --snapshot snapshot.json --output offline.html
```

The second command reads a saved snapshot without network access. For bare run IDs on the command line set `BEFOND_WANDB_PROJECT=ENTITY/PROJECT`. Use `--cache-dir` to choose where the local W&B read cache is stored.
