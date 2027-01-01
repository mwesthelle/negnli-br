# NegNLI-BR dataset construction

Builds the 9,350-row NegNLI-BR from the entailment pairs of ASSIN 2 and InferBR. The `negnli` package does the work; `NegNLI_BR_v2_dataset_construction.py` is the [marimo](https://marimo.io) notebook that runs it.

Run from this directory, which has its own environment:

```bash
uv sync
uv run pytest
uv run marimo edit NegNLI_BR_v2_dataset_construction.py
```

The notebook downloads the two sources and the Stanza Portuguese models, parses every sentence, and writes `build/negnli_br_v2.csv` and `build/eligibility_decisions.csv`. Use the locked versions (Stanza 1.11.0, torch 2.10.0) to get the same parses.

Known issue: the last cell, which writes a dataset card, fails because `BuildConfig` has no `describe` method. Both CSV files are already written by then.

To run the extraction on the result, pass `--dataset-file dataset_construction/build/negnli_br_v2.csv` to `main.py`.
