# Cell 03 - Build Master Edge Table From Shared Addresses

```python
# Restrict NPPES to providers present in the target-year node table.
valid_npis = set(node_table["Rndrng_NPI"].unique())
nppes_use = nppes[nppes["Rndrng_NPI"].isin(valid_npis)].copy()

# Group providers by normalized address key.
shared_addresses = (
    nppes_use.groupby("address_key")["Rndrng_NPI"]
    .apply(lambda x: sorted(set(x)))
    .reset_index(name="npis")
)
shared_addresses["count"] = shared_addresses["npis"].apply(len)

# Keep only addresses within the retained suspicious range (2-10 providers).
shared_retained = shared_addresses[
    (shared_addresses["count"] >= MIN_NPI_PER_ADDRESS) &
    (shared_addresses["count"] <= MAX_NPI_PER_ADDRESS)
].copy()

# Build pair edges and keep a counter for repeated co-location (weight support).
edge_counter = {}
for npis in shared_retained["npis"]:
    for a, b in combinations(npis, 2):
        key = (a, b) if a < b else (b, a)
        edge_counter[key] = edge_counter.get(key, 0) + 1

# Convert edge counter to master edge table.
edge_table = pd.DataFrame(
    [(k[0], k[1], v) for k, v in edge_counter.items()],
    columns=["source_npi", "target_npi", "shared_address_count"]
)

# Add simple weight variants used later for community detection comparisons.
edge_table["w_binary"] = 1.0
edge_table["w_count"] = edge_table["shared_address_count"].astype(float)
edge_table["w_log_count"] = np.log1p(edge_table["shared_address_count"].astype(float))

# Persist edge artifacts for reproducibility and restartability.
shared_addresses.to_parquet(os.path.join(RESULTS_PATH, "shared_addresses_all.parquet"), index=False)
shared_retained.to_parquet(os.path.join(RESULTS_PATH, "shared_addresses_retained_2_10.parquet"), index=False)
edge_table.to_parquet(os.path.join(RESULTS_PATH, "master_edge_table_2023.parquet"), index=False)

print(f"All addresses:      {len(shared_addresses):,}")
print(f"Retained addresses: {len(shared_retained):,}")
print(f"Master edges:       {len(edge_table):,}")
print(edge_table[["shared_address_count", "w_count", "w_log_count"]].describe().round(3))

# Free temporary objects to reduce RAM pressure.
del edge_counter, nppes_use
gc.collect()
```

