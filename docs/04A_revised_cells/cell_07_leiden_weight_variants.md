# Cell 07 - Leiden Community Detection Across Weight Variants

```python
# Define weight variants for Experiment 1.
weight_variants = ["w_binary", "w_count", "w_log_count"]

# Prepare containers for memberships and summary metrics.
community_membership_frames = []
community_metric_rows = []

# Run Leiden for each weighting strategy and save immediately.
for w_name in weight_variants:
    print(f"\nRunning Leiden for {w_name} ...")

    # Run Leiden modularity partition on the same retained graph, varying only edge weights.
    part = la.find_partition(
        g,
        la.ModularityVertexPartition,
        weights=g.es[w_name],
        seed=RANDOM_SEED,
    )

    # Extract node-level community assignment.
    comm_id = np.array(part.membership, dtype=np.int64)
    tmp = pd.DataFrame({
        "node_id": np.arange(g.vcount(), dtype=np.int64),
        "weight_variant": w_name,
        "community_id": comm_id,
    })
    community_membership_frames.append(tmp)

    # Compute basic experiment metrics for this variant.
    sizes = pd.Series(comm_id).value_counts()
    modularity = g.modularity(comm_id, weights=g.es[w_name])
    community_metric_rows.append({
        "weight_variant": w_name,
        "modularity": float(modularity),
        "num_communities": int(sizes.shape[0]),
        "mean_community_size": float(sizes.mean()),
        "median_community_size": float(sizes.median()),
        "max_community_size": int(sizes.max()),
    })

    print(f"Done: {w_name} | modularity={modularity:.4f} | communities={sizes.shape[0]:,}")

# Combine and persist outputs.
community_membership = pd.concat(community_membership_frames, ignore_index=True)
community_metrics = pd.DataFrame(community_metric_rows).sort_values("modularity", ascending=False)

community_membership.to_parquet(os.path.join(RESULTS_PATH, "community_membership_by_weight.parquet"), index=False)
community_metrics.to_csv(os.path.join(RESULTS_PATH, "community_metrics_by_weight.csv"), index=False)

print("\nCommunity metrics:")
print(community_metrics.to_string(index=False))
```

