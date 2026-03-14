# Cell 05 - Build igraph Object and Compute Components

```python
# Build edge tuples from numeric IDs once for graph construction.
edge_tuples = list(zip(edge_numeric["source_id"].tolist(), edge_numeric["target_id"].tolist()))

# Initialize igraph graph from retained edge list.
g = ig.Graph()
g.add_vertices(len(node_id_map))
g.add_edges(edge_tuples)

# Attach edge-weight variants for later Leiden comparisons.
g.es["w_binary"] = edge_numeric["w_binary"].astype(float).tolist()
g.es["w_count"] = edge_numeric["w_count"].astype(float).tolist()
g.es["w_log_count"] = edge_numeric["w_log_count"].astype(float).tolist()

# Compute connected components and assign component IDs.
components = g.components(mode="WEAK")
membership = np.array(components.membership, dtype=np.int64)
comp_sizes = np.array(components.sizes(), dtype=np.int64)

# Add component metadata to node table.
node_numeric = node_numeric.sort_values("node_id").reset_index(drop=True)
node_numeric["component_id"] = membership
node_numeric["component_size"] = comp_sizes[membership]

# Save component-enriched nodes.
node_numeric.to_parquet(os.path.join(RESULTS_PATH, "node_table_with_components.parquet"), index=False)

print(f"igraph nodes: {g.vcount():,}")
print(f"igraph edges: {g.ecount():,}")
print(f"connected components: {len(comp_sizes):,}")
print(pd.Series(comp_sizes).describe().round(2))
```

