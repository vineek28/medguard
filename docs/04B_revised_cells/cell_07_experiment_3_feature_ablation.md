# Cell 07 - Experiment 3: Feature Ablation (OOM-Safe)

```python
# Keep original tensors for restoration.
x_full = data.x.clone()
edge_full = data.edge_index.clone()

# Locate feature groups.
all_cols = z_cols + struct_cols
z_idx = [all_cols.index(c) for c in z_cols]
struct_idx = [all_cols.index(c) for c in struct_cols]

# Top-10 fraud-signal z features from previous notebooks.
top10 = [
    "z_services_per_beneficiary", "z_high_freq_code_count", "z_total_payment",
    "z_max_srvcs_per_bene", "z_em_upcoding_ratio", "z_npi_age_months",
    "z_charge_to_payment_ratio", "z_mean_srvcs_per_bene", "z_em_level5_to_level3",
    "z_opioid_rate",
]
top10_idx = [all_cols.index(c) for c in top10 if c in all_cols]

ablation_rows = []

def run_ablation_variant(variant_name, x_variant, edge_variant):
    data.x = x_variant
    data.edge_index = edge_variant
    cfg = TrainConfig(
        model_name="sage",
        in_channels=int(x_variant.size(1)),
        num_layers=2,
        hidden_channels=64,
        batch_size=4096,
        epochs=60,
        patience=15,
        num_neighbors=[15, 10],
    )
    _, metrics = train_with_neighbor_sampling(data, cfg)
    row = {"experiment": "feature_ablation", "variant": variant_name}
    row.update(metrics)
    ablation_rows.append(row)

# A. Full features + graph.
run_ablation_variant("A_full_features_plus_graph", x_full, edge_full)

# B. Features only (no graph edges).
empty_edges = torch.empty((2, 0), dtype=torch.long)
run_ablation_variant("B_features_only_no_graph", x_full, empty_edges)

# C. Structure only (compact structural features; no dense identity matrix).
x_struct_only = x_full[:, struct_idx]
run_ablation_variant("C_structure_only_compact", x_struct_only, edge_full)

# D. Top-10 billing z-features + graph.
x_top10 = x_full[:, top10_idx]
run_ablation_variant("D_top10_z_features_plus_graph", x_top10, edge_full)

# E. Graph + random embeddings only (alternative structure signal).
x_rand = torch.randn((data.num_nodes, 16), dtype=torch.float32)
run_ablation_variant("E_graph_with_random_16d_embeddings", x_rand, edge_full)

# Restore original data object.
data.x = x_full
data.edge_index = edge_full

ablation_df = pd.DataFrame(ablation_rows).sort_values("test_auprc", ascending=False).reset_index(drop=True)
ablation_df.to_csv(os.path.join(GRAPH_04B_PATH, "exp3_feature_ablation.csv"), index=False)

print("\nFeature ablation results:")
print(ablation_df.to_string(index=False))
```

