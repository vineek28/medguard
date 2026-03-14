# Cell 04 - Create Node-ID Map and Numeric Edge List

```python
# Collect all NPIs that appear in retained edges.
edge_nodes = pd.Index(edge_table["source_npi"]).append(pd.Index(edge_table["target_npi"])).unique()

# Build contiguous integer IDs once and persist mapping to disk.
node_id_map = pd.DataFrame({
    "Rndrng_NPI": edge_nodes.astype(str),
    "node_id": np.arange(len(edge_nodes), dtype=np.int64),
})

# Join map for source and target integer node IDs.
edge_numeric = edge_table.merge(
    node_id_map.rename(columns={"Rndrng_NPI": "source_npi", "node_id": "source_id"}),
    on="source_npi",
    how="left",
).merge(
    node_id_map.rename(columns={"Rndrng_NPI": "target_npi", "node_id": "target_id"}),
    on="target_npi",
    how="left",
)

# Join map back to node table for graph-ready node attributes.
node_numeric = node_id_map.merge(node_table, on="Rndrng_NPI", how="left")

# Persist graph-ready tables.
node_id_map.to_parquet(os.path.join(RESULTS_PATH, "node_id_map.parquet"), index=False)
edge_numeric.to_parquet(os.path.join(RESULTS_PATH, "edge_table_numeric.parquet"), index=False)
node_numeric.to_parquet(os.path.join(RESULTS_PATH, "node_table_numeric.parquet"), index=False)

print(f"Mapped nodes: {len(node_id_map):,}")
print(f"Numeric edges: {len(edge_numeric):,}")
print("Saved: node_id_map.parquet, edge_table_numeric.parquet, node_table_numeric.parquet")
```

