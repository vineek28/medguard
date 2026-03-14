# Cell 06 - Compute Network Features (Retained Graph)

```python
# Compute basic graph topology features from retained graph.
degree = np.array(g.degree(), dtype=np.float32)
clustering = np.array(g.transitivity_local_undirected(mode="zero"), dtype=np.float32)

# Compute PageRank once using count weights.
pagerank = np.array(g.pagerank(weights=g.es["w_count"]), dtype=np.float32)

# Build quick lookup arrays for neighbor summaries.
node_numeric = node_numeric.sort_values("node_id").reset_index(drop=True)
is_strong_fraud = (node_numeric["label_strength"] == "strong").astype(np.float32).values
ensemble_score = node_numeric["ensemble_score"].fillna(0).astype(np.float32).values

# Compute neighbor fraud-rate and neighbor average anomaly score.
neighbor_fraud_rate = np.zeros(g.vcount(), dtype=np.float32)
neighbor_avg_anomaly = np.zeros(g.vcount(), dtype=np.float32)

for vid in range(g.vcount()):
    nbrs = g.neighbors(vid)
    if len(nbrs) == 0:
        neighbor_fraud_rate[vid] = 0.0
        neighbor_avg_anomaly[vid] = 0.0
    else:
        nbrs_arr = np.array(nbrs, dtype=np.int64)
        neighbor_fraud_rate[vid] = float(is_strong_fraud[nbrs_arr].mean())
        neighbor_avg_anomaly[vid] = float(ensemble_score[nbrs_arr].mean())

# Attach network features to node table.
node_numeric["degree"] = degree
node_numeric["log_degree"] = np.log1p(degree)
node_numeric["clustering_coeff"] = clustering
node_numeric["pagerank_w_count"] = pagerank
node_numeric["neighbor_fraud_rate"] = neighbor_fraud_rate
node_numeric["neighbor_avg_anomaly"] = neighbor_avg_anomaly

# Save network feature table for downstream GNN and tabular enrichment.
node_numeric.to_parquet(os.path.join(RESULTS_PATH, "network_features_retained_graph.parquet"), index=False)

print("Network features computed and saved.")
print(node_numeric[["degree", "clustering_coeff", "pagerank_w_count", "neighbor_fraud_rate", "neighbor_avg_anomaly"]].describe().round(4))
```

