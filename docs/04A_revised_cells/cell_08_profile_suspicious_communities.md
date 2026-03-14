# Cell 08 - Build Suspicious Community Profile Table

```python
# Pick best variant by modularity for profiling.
best_variant = community_metrics.iloc[0]["weight_variant"]
print(f"Best variant selected for profiling: {best_variant}")

# Keep memberships only for the selected variant.
best_membership = community_membership[community_membership["weight_variant"] == best_variant].copy()

# Merge community labels into node table.
profile_df = node_numeric.merge(best_membership[["node_id", "community_id"]], on="node_id", how="left")

# Aggregate community-level fraud and anomaly statistics.
community_profile = profile_df.groupby("community_id").agg(
    community_size=("node_id", "count"),
    strong_fraud_count=("label_strength", lambda s: (s == "strong").sum()),
    fraud_rate=("label_strength", lambda s: (s == "strong").mean()),
    mean_ensemble_score=("ensemble_score", "mean"),
    mean_neighbor_fraud_rate=("neighbor_fraud_rate", "mean"),
    mean_degree=("degree", "mean"),
).reset_index()

# Add useful ranking columns to identify suspicious rings quickly.
community_profile["risk_signal"] = (
    community_profile["fraud_rate"].fillna(0) * 0.5 +
    community_profile["mean_neighbor_fraud_rate"].fillna(0) * 0.3 +
    community_profile["mean_ensemble_score"].fillna(0) * 0.2
)

community_profile = community_profile.sort_values(
    ["risk_signal", "strong_fraud_count", "community_size"],
    ascending=[False, False, False],
).reset_index(drop=True)

# Save profile table and the top suspicious subset.
community_profile.to_parquet(os.path.join(RESULTS_PATH, f"community_profile_{best_variant}.parquet"), index=False)
community_profile.head(500).to_parquet(
    os.path.join(RESULTS_PATH, f"community_profile_{best_variant}_top500.parquet"),
    index=False
)

print("Top suspicious communities:")
print(community_profile.head(20).to_string(index=False))
```

