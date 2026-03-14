# Cell 09 - Hetero Training + Camouflage Robustness Check

```python
class HeteroSAGE(nn.Module):
    def __init__(self, hidden=64, out=2, dropout=0.5):
        super().__init__()
        self.conv1 = HeteroConv({
            ("provider", "linked_to", "provider"): SAGEConv((-1, -1), hidden),
            ("provider", "bills", "hcpcs"): SAGEConv((-1, -1), hidden),
            ("hcpcs", "billed_by", "provider"): SAGEConv((-1, -1), hidden),
        }, aggr="mean")
        self.conv2 = HeteroConv({
            ("provider", "linked_to", "provider"): SAGEConv((-1, -1), out),
            ("provider", "bills", "hcpcs"): SAGEConv((-1, -1), out),
            ("hcpcs", "billed_by", "provider"): SAGEConv((-1, -1), out),
        }, aggr="mean")
        self.dropout = dropout

    def forward(self, x_dict, edge_index_dict):
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {k: F.relu(v) for k, v in x_dict.items()}
        x_dict = {k: F.dropout(v, p=self.dropout, training=self.training) for k, v in x_dict.items()}
        x_dict = self.conv2(x_dict, edge_index_dict)
        return x_dict


# Build simple provider masks for hetero training.
p_n = hetero["provider"].num_nodes
idx = np.arange(p_n)
y = hetero["provider"].y.cpu().numpy()
tr, te, ytr, yte = train_test_split(idx, y, test_size=0.30, random_state=SEED, stratify=y)
va, te, yva, yte = train_test_split(te, yte, test_size=0.50, random_state=SEED, stratify=yte)
train_mask_h = torch.zeros(p_n, dtype=torch.bool); train_mask_h[tr] = True
val_mask_h = torch.zeros(p_n, dtype=torch.bool); val_mask_h[va] = True
test_mask_h = torch.zeros(p_n, dtype=torch.bool); test_mask_h[te] = True

# Train full-batch hetero model on retained graph.
hetero = hetero.to(device)
model_h = HeteroSAGE(hidden=64, out=2, dropout=0.5).to(device)
opt = torch.optim.Adam(model_h.parameters(), lr=0.005, weight_decay=5e-4)
crit = nn.CrossEntropyLoss()

best = -np.inf
best_state = None
wait = 0
patience = 12

for epoch in range(1, 51):
    model_h.train()
    opt.zero_grad()
    out = model_h(hetero.x_dict, hetero.edge_index_dict)["provider"]
    loss = crit(out[train_mask_h], hetero["provider"].y[train_mask_h])
    loss.backward()
    opt.step()

    model_h.eval()
    with torch.no_grad():
        out = model_h(hetero.x_dict, hetero.edge_index_dict)["provider"]
        prob = F.softmax(out, dim=1)[:, 1].detach().cpu().numpy()
        y_np = hetero["provider"].y.detach().cpu().numpy()
        val_auc = roc_auc_score(y_np[val_mask_h.cpu().numpy()], prob[val_mask_h.cpu().numpy()])
        val_ap = average_precision_score(y_np[val_mask_h.cpu().numpy()], prob[val_mask_h.cpu().numpy()])
    if val_auc > best:
        best = val_auc
        best_state = {k: v.detach().cpu().clone() for k, v in model_h.state_dict().items()}
        wait = 0
    else:
        wait += 1
    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:03d} | loss={loss.item():.5f} | val_auc={val_auc:.4f} | val_ap={val_ap:.4f}")
    if wait >= patience:
        print(f"Early stop at epoch {epoch}")
        break

if best_state is not None:
    model_h.load_state_dict(best_state)

model_h.eval()
with torch.no_grad():
    out = model_h(hetero.x_dict, hetero.edge_index_dict)["provider"]
    prob = F.softmax(out, dim=1)[:, 1].detach().cpu().numpy()
    y_np = hetero["provider"].y.detach().cpu().numpy()
    test_auc = roc_auc_score(y_np[test_mask_h.cpu().numpy()], prob[test_mask_h.cpu().numpy()])
    test_ap = average_precision_score(y_np[test_mask_h.cpu().numpy()], prob[test_mask_h.cpu().numpy()])

hetero_result = pd.DataFrame([{
    "experiment": "hetero_retained",
    "test_roc_auc": test_auc,
    "test_auprc": test_ap,
    "providers": int(hetero["provider"].num_nodes),
    "codes": int(hetero["hcpcs"].num_nodes),
}])
hetero_result.to_csv(os.path.join(GRAPH_04B_PATH, "exp5_hetero_result.csv"), index=False)
print(hetero_result.to_string(index=False))

# Camouflage stress test (compact): drop top-degree low-anomaly neighbors from provider-only graph.
deg = nodes["degree"].fillna(0).values
score = nodes["ensemble_score"].fillna(0).values
low_anom = score <= np.quantile(score, 0.30)
high_deg = deg >= np.quantile(deg, 0.85)
drop_nodes = set(nodes.loc[low_anom & high_deg, "node_id"].astype(int).tolist())

mask_keep = ~edges["source_id"].isin(drop_nodes) & ~edges["target_id"].isin(drop_nodes)
edges_cam = edges[mask_keep].copy()

edge_cam_index = torch.tensor(
    np.vstack([
        np.concatenate([edges_cam["source_id"].values, edges_cam["target_id"].values]),
        np.concatenate([edges_cam["target_id"].values, edges_cam["source_id"].values]),
    ]),
    dtype=torch.long,
)

data_cam = Data(
    x=data.x.clone(),
    y=data.y.clone(),
    edge_index=edge_cam_index,
    train_mask=data.train_mask.clone(),
    val_mask=data.val_mask.clone(),
    test_mask=data.test_mask.clone(),
)

cfg_cam = TrainConfig(model_name="sage", in_channels=data_cam.num_node_features, num_layers=2, num_neighbors=[15, 10])
_, cam_metrics = train_with_neighbor_sampling(data_cam, cfg_cam)
cam_df = pd.DataFrame([{"experiment": "camouflage_stress", **cam_metrics, "dropped_nodes": len(drop_nodes)}])
cam_df.to_csv(os.path.join(GRAPH_04B_PATH, "exp_bonus_camouflage.csv"), index=False)
print(cam_df.to_string(index=False))
```

