# Cell 02 - Load Inputs and Prepare Node Table

```python
# Load required processed tables from previous notebooks.
nppes = pd.read_parquet(os.path.join(PROCESSED_PATH, "nppes_filtered.parquet"))
anomaly = pd.read_parquet(os.path.join(PROCESSED_PATH, "anomaly_scores.parquet"))
zscore = pd.read_parquet(os.path.join(PROCESSED_PATH, "zscore_features.parquet"))

# Keep only the year we want for graph construction.
anomaly_y = anomaly[anomaly["year"] == TARGET_YEAR].copy()
zscore_y = zscore[zscore["year"] == TARGET_YEAR].copy()

# Prepare NPPES address fields used for provider co-location edges.
nppes = nppes.rename(columns={"NPI": "Rndrng_NPI"}).copy()
nppes["Rndrng_NPI"] = nppes["Rndrng_NPI"].astype(str)

# Normalize address, city, and state so equivalent addresses map together.
nppes["addr_line"] = (
    nppes["Provider First Line Business Practice Location Address"]
    .fillna("")
    .str.upper()
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
    .str.replace(r"(SUITE|STE|UNIT|APT|#)\s*\w*", "", regex=True)
    .str.strip()
)
nppes["addr_city"] = nppes["Provider Business Practice Location Address City Name"].fillna("").str.upper().str.strip()
nppes["addr_state"] = nppes["Provider Business Practice Location Address State Name"].fillna("").str.upper().str.strip()

# Build final normalized key used to group providers by shared practice address.
nppes["address_key"] = nppes["addr_line"] + "|" + nppes["addr_city"] + "|" + nppes["addr_state"]

# Build base node table from anomaly outputs (this is the provider universe for graph analysis).
node_table = anomaly_y[
    ["Rndrng_NPI", "year", "ensemble_score", "xgb_score", "label", "label_strength", "risk_tier"]
].copy()
node_table["Rndrng_NPI"] = node_table["Rndrng_NPI"].astype(str)

# Merge a compact set of z-score features for later graph-feature engineering.
z_cols = [c for c in zscore_y.columns if c.startswith("z_")]
node_table = node_table.merge(
    zscore_y[["Rndrng_NPI", "year"] + z_cols],
    on=["Rndrng_NPI", "year"],
    how="left",
)

# Save node table early so the run is restartable.
node_table.to_parquet(os.path.join(RESULTS_PATH, "node_table_2023.parquet"), index=False)

print(f"NPPES rows: {len(nppes):,}")
print(f"Node table rows ({TARGET_YEAR}): {len(node_table):,}")
print(f"Z-score columns merged: {len(z_cols)}")
```

