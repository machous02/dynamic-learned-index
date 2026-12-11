# LMI Evaluation

Analysis of how the Learned Metric Index (LMI) degrades under different insert patterns, compared against a DLI with a fixed index structure.

## Entry point: `clustered_dataset_analysis.py`

Runs a controlled experiment that inserts data in different orderings (uniform, clustered, distribution shift) and measures the effect on LMI recall over time. Results are saved to `experiments/lmi_evaluation/experiment_results/<timestamp>/`.

```shell
uv run python experiments/lmi_evaluation/clustered_dataset_analysis.py
```

No CLI arguments — configure the run by editing the constants at the top of the file - how much of the data is used for training, which clusters are used for distribution shift.

**What it measures:**
- Recall degradation of LMI as data distribution shifts away from the training distribution
- Comparison against DLI which adapts via incremental retraining
- PCA-based cluster visualizations to illustrate distribution shift

**Output:**
- CSV files with per-batch recall and build statistics
- Interactive Plotly HTML plots (`clusters.html` and recall curves)
- Saved to a timestamped subdirectory under `experiment_results/`
