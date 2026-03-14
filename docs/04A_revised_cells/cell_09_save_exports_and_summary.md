# Cell 09 - Save Clean Exports for 04B and Article Assets

```python
# Build a compact export for 04B GNN preparation.
gnn_ready = profile_df[
    [
        "Rndrng_NPI", "node_id", "year", "label", "label_strength",
        "ensemble_score", "xgb_score", "risk_tier", "component_id", "component_size",
        "degree", "log_degree", "clustering_coeff", "pagerank_w_count",
        "neighbor_fraud_rate", "neighbor_avg_anomaly"
    ] + z_cols
].copy()

# Save GNN-ready node table and numeric edge table.
gnn_ready.to_parquet(os.path.join(RESULTS_PATH, "gnn_ready_nodes_2023.parquet"), index=False)
edge_numeric[["source_id", "target_id", "w_binary", "w_count", "w_log_count"]].to_parquet(
    os.path.join(RESULTS_PATH, "gnn_ready_edges_2023.parquet"),
    index=False,
)

# Print final summary for this revised 04A first part.
print("=" * 70)
print("NOTEBOOK 04A (REVISED) - FIRST PART COMPLETE")
print("=" * 70)
print(f"Node table rows:                 {len(gnn_ready):,}")
print(f"Edge table rows:                 {len(edge_numeric):,}")
print(f"Connected components:            {profile_df['component_id'].nunique():,}")
print(f"Best community weight variant:   {best_variant}")
print(f"Community profile rows:          {len(community_profile):,}")
print("\nSaved artifacts:")
print("  - node_table_2023.parquet")
print("  - master_edge_table_2023.parquet")
print("  - node_id_map.parquet")
print("  - edge_table_numeric.parquet")
print("  - network_features_retained_graph.parquet")
print("  - community_membership_by_weight.parquet")
print("  - community_metrics_by_weight.csv")
print("  - community_profile_<best_variant>.parquet")
print("  - gnn_ready_nodes_2023.parquet")
print("  - gnn_ready_edges_2023.parquet")
```

