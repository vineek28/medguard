# Cell 10 - Collect Results and Export Unified 04B Summary

```python
result_files = [
    ("exp2_architecture_comparison.csv", "exp2_architecture"),
    ("exp3_feature_ablation.csv", "exp3_ablation"),
    ("exp4_depth_study.csv", "exp4_depth"),
    ("exp5_hetero_result.csv", "exp5_hetero"),
    ("exp_bonus_camouflage.csv", "exp_bonus_camouflage"),
]

frames = []
for f, tag in result_files:
    path = os.path.join(GRAPH_04B_PATH, f)
    if os.path.exists(path):
        df = pd.read_csv(path)
        df["result_table"] = tag
        frames.append(df)
    else:
        print(f"Missing (skip): {f}")

if len(frames) > 0:
    summary = pd.concat(frames, ignore_index=True, sort=False)
    summary.to_csv(os.path.join(GRAPH_04B_PATH, "04B_experiment_summary.csv"), index=False)
    print("Saved: 04B_experiment_summary.csv")
    print(summary.head(30).to_string(index=False))
else:
    print("No result files found yet.")

print("\n04B revised experimentation pipeline complete.")
```

