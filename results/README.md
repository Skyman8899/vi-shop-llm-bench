# Results

Pending — will be filled after runs on AMD Developer Cloud.

This directory is where a real run writes `metrics.csv`, `metrics.json`, and `samples.jsonl`. Those files are gitignored under `results/runs/` until someone reviews them and chooses to publish them.

Do not commit output from `--dry-run`. That path uses a mock backend. Its timings are not GPU measurements.
