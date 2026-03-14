# Cell 08 - Experiment 5: Heterogeneous Graph (Retained Scope)

```python
# This experiment builds a provider<->HCPCS heterograph on a retained provider subset.
# Keep subset small enough for stable training and memory safety.

import warnings
warnings.filterwarnings("ignore")

TOP_PROVIDER_N = 10000  # memory-safe retained scope
TOP_HCPCS_K = 3000      # most frequent code nodes retained

# Retain top-risk providers that also exist in graph node table.
nodes_ranked = nodes.sort_values("ensemble_score", ascending=False).head(TOP_PROVIDER_N).copy()
provider_npis = set(nodes_ranked["Rndrng_NPI"].astype(str).tolist())

# Load HCPCS-level file and keep only retained providers.
hcpcs_path = os.path.join(PROCESSED_PATH, "physician_hcpcs_2023.parquet")
hcpcs = pd.read_parquet(hcpcs_path, columns=["Rndrng_NPI", "HCPCS_Cd", "Tot_Srvcs"])
hcpcs["Rndrng_NPI"] = hcpcs["Rndrng_NPI"].astype(str)
hcpcs = hcpcs[hcpcs["Rndrng_NPI"].isin(provider_npis)].copy()

# Keep top-K HCPCS codes by service volume within retained providers.
top_codes = (
    hcpcs.groupby("HCPCS_Cd")["Tot_Srvcs"].sum().sort_values(ascending=False).head(TOP_HCPCS_K).index
)
hcpcs = hcpcs[hcpcs["HCPCS_Cd"].isin(top_codes)].copy()

# Provider id map for retained subset.
p_map = nodes_ranked[["Rndrng_NPI", "node_id"]].drop_duplicates().copy()
p_map = p_map.rename(columns={"node_id": "provider_id"}).reset_index(drop=True)

# HCPCS id map.
code_map = pd.DataFrame({"HCPCS_Cd": sorted(hcpcs["HCPCS_Cd"].unique())})
code_map["code_id"] = np.arange(len(code_map), dtype=np.int64)

# Build provider->code edges.
pc = hcpcs.groupby(["Rndrng_NPI", "HCPCS_Cd"], as_index=False)["Tot_Srvcs"].sum()
pc = pc.merge(p_map, on="Rndrng_NPI", how="inner").merge(code_map, on="HCPCS_Cd", how="inner")

# Build provider-provier graph edges restricted to retained providers.
p_ids = set(p_map["provider_id"].tolist())
edge_pp = edges[(edges["source_id"].isin(p_ids)) & (edges["target_id"].isin(p_ids))].copy()

# Build HeteroData.
hetero = HeteroData()

# Provider node features/labels.
p_sorted = nodes_ranked.sort_values("node_id").reset_index(drop=True)
hetero["provider"].x = torch.tensor(p_sorted[z_cols + struct_cols].fillna(0).astype(np.float32).values)
hetero["provider"].y = torch.tensor((p_sorted["label_strength"] == "strong").astype(np.int64).values)

# HCPCS node features as simple 1D frequency proxy.
code_freq = pc.groupby("code_id")["Tot_Srvcs"].sum().reindex(code_map["code_id"]).fillna(0).values.astype(np.float32)
hetero["hcpcs"].x = torch.tensor(np.log1p(code_freq).reshape(-1, 1))

# Provider-provider edges.
hetero["provider", "linked_to", "provider"].edge_index = torch.tensor(
    np.vstack([edge_pp["source_id"].values, edge_pp["target_id"].values]), dtype=torch.long
)

# Provider-code edges and reverse edges.
hetero["provider", "bills", "hcpcs"].edge_index = torch.tensor(
    np.vstack([pc["provider_id"].values, pc["code_id"].values]), dtype=torch.long
)
hetero["hcpcs", "billed_by", "provider"].edge_index = torch.tensor(
    np.vstack([pc["code_id"].values, pc["provider_id"].values]), dtype=torch.long
)

print(hetero)
print(f"Retained providers: {hetero['provider'].num_nodes:,}")
print(f"Retained HCPCS nodes: {hetero['hcpcs'].num_nodes:,}")
```

