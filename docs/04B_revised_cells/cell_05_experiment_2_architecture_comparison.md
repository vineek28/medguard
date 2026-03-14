# Cell 05 - Experiment 2: Architecture Comparison (GCN vs GraphSAGE vs GAT)

```python
arch_rows = []
trained_models = {}

for model_name in ["gcn", "sage", "gat"]:
    print("\n" + "=" * 70)
    print(f"Training architecture: {model_name.upper()}")
    print("=" * 70)

    cfg = TrainConfig(
        model_name=model_name,
        in_channels=data.num_node_features,
        num_layers=2,
        hidden_channels=64,
        batch_size=4096,
        epochs=60,
        patience=15,
        num_neighbors=[15, 10],
    )

    model, metrics = train_with_neighbor_sampling(data, cfg)
    trained_models[model_name] = model

    row = {"experiment": "arch_compare", "model": model_name}
    row.update(metrics)
    arch_rows.append(row)

arch_df = pd.DataFrame(arch_rows).sort_values("test_auprc", ascending=False).reset_index(drop=True)
arch_df.to_csv(os.path.join(GRAPH_04B_PATH, "exp2_architecture_comparison.csv"), index=False)

print("\nArchitecture comparison results:")
print(arch_df.to_string(index=False))
```

