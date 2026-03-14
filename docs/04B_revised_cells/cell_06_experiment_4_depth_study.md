# Cell 06 - Experiment 4: Neighborhood Depth Study (GraphSAGE)

```python
# Use GraphSAGE as depth-study backbone (usually strongest scalable baseline).
depth_rows = []

for depth in [1, 2, 3, 4]:
    print("\n" + "=" * 70)
    print(f"Depth experiment: GraphSAGE with {depth} layer(s)")
    print("=" * 70)

    # For deeper models, expand neighbor fanout.
    neighbor_map = {
        1: [20],
        2: [20, 10],
        3: [20, 10, 5],
        4: [20, 10, 5, 5],
    }

    cfg = TrainConfig(
        model_name="sage",
        in_channels=data.num_node_features,
        num_layers=depth,
        hidden_channels=64,
        batch_size=4096,
        epochs=60,
        patience=15,
        num_neighbors=neighbor_map[depth],
    )

    _, metrics = train_with_neighbor_sampling(data, cfg)
    row = {"experiment": "depth_study", "model": "sage", "layers": depth}
    row.update(metrics)
    depth_rows.append(row)

depth_df = pd.DataFrame(depth_rows).sort_values("test_auprc", ascending=False).reset_index(drop=True)
depth_df.to_csv(os.path.join(GRAPH_04B_PATH, "exp4_depth_study.csv"), index=False)

print("\nDepth study results:")
print(depth_df.to_string(index=False))
```

