# Cell 02 - Load 04A Artifacts and Build PyG Data

```python
# Load node/edge artifacts produced in 04A.
nodes = pd.read_parquet(os.path.join(GRAPH_04A_PATH, "gnn_ready_nodes_2023.parquet"))
edges = pd.read_parquet(os.path.join(GRAPH_04A_PATH, "gnn_ready_edges_2023.parquet"))

# Keep only nodes that have valid labels and features.
nodes = nodes.sort_values("node_id").reset_index(drop=True)
assert (nodes["node_id"].values == np.arange(len(nodes))).all(), "node_id must be contiguous and sorted."

# Feature set: 20 z-score features + compact structural features from 04A.
z_cols = [c for c in nodes.columns if c.startswith("z_")]
struct_cols = ["degree", "log_degree", "clustering_coeff", "pagerank_w_count", "neighbor_fraud_rate", "neighbor_avg_anomaly"]
feature_cols = z_cols + struct_cols

# Fill missing feature values.
X = nodes[feature_cols].fillna(0).astype(np.float32).values
y = (nodes["label_strength"] == "strong").astype(np.int64).values

# Build undirected edge index (both directions).
src = edges["source_id"].astype(np.int64).values
dst = edges["target_id"].astype(np.int64).values
edge_index = np.vstack([
    np.concatenate([src, dst]),
    np.concatenate([dst, src]),
])

data = Data(
    x=torch.tensor(X, dtype=torch.float32),
    y=torch.tensor(y, dtype=torch.long),
    edge_index=torch.tensor(edge_index, dtype=torch.long),
)

print(f"Nodes: {data.num_nodes:,}")
print(f"Edges (undirected doubled): {data.edge_index.size(1):,}")
print(f"Features: {data.num_node_features}")
print(f"Strong fraud labels: {int(data.y.sum().item()):,} ({data.y.float().mean().item()*100:.4f}%)")
```

