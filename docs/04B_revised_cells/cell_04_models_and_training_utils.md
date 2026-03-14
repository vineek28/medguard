# Cell 04 - Models and Training Utilities (Neighbor Sampling)

```python
@dataclass
class TrainConfig:
    model_name: str
    in_channels: int
    hidden_channels: int = 64
    out_channels: int = 2
    num_layers: int = 2
    dropout: float = 0.5
    lr: float = 0.005
    weight_decay: float = 5e-4
    epochs: int = 60
    patience: int = 15
    batch_size: int = 4096
    num_neighbors: list = None

    def __post_init__(self):
        if self.num_neighbors is None:
            self.num_neighbors = [15, 10]


class GCNNet(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        self.convs.append(GCNConv(hidden_channels, out_channels))
        self.dropout = dropout

    def forward(self, x, edge_index):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x


class SAGENet(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
        self.convs.append(SAGEConv(hidden_channels, out_channels))
        self.dropout = dropout

    def forward(self, x, edge_index):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x


class GATNet(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5, heads=4):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout))
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout))
        self.convs.append(GATConv(hidden_channels * heads, out_channels, heads=1, concat=False, dropout=dropout))
        self.dropout = dropout

    def forward(self, x, edge_index):
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x


def build_model(cfg: TrainConfig):
    if cfg.model_name == "gcn":
        return GCNNet(cfg.in_channels, cfg.hidden_channels, cfg.out_channels, cfg.num_layers, cfg.dropout).to(device)
    if cfg.model_name == "sage":
        return SAGENet(cfg.in_channels, cfg.hidden_channels, cfg.out_channels, cfg.num_layers, cfg.dropout).to(device)
    if cfg.model_name == "gat":
        return GATNet(cfg.in_channels, cfg.hidden_channels, cfg.out_channels, cfg.num_layers, cfg.dropout).to(device)
    raise ValueError(f"Unknown model_name: {cfg.model_name}")


@torch.no_grad()
def evaluate_fullgraph(model, data_eval):
    model.eval()
    logits = model(data_eval.x.to(device), data_eval.edge_index.to(device))
    prob = F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
    y_true = data_eval.y.cpu().numpy()
    metrics = {}
    for split_name, mask in [("val", data_eval.val_mask), ("test", data_eval.test_mask)]:
        idx = mask.cpu().numpy()
        y_s = y_true[idx]
        p_s = prob[idx]
        if len(np.unique(y_s)) < 2:
            metrics[f"{split_name}_roc_auc"] = np.nan
            metrics[f"{split_name}_auprc"] = np.nan
        else:
            metrics[f"{split_name}_roc_auc"] = roc_auc_score(y_s, p_s)
            metrics[f"{split_name}_auprc"] = average_precision_score(y_s, p_s)
    return metrics


def train_with_neighbor_sampling(data_base, cfg: TrainConfig):
    model = build_model(cfg)

    # Positive class weighting for severe imbalance.
    y_train = data_base.y[data_base.train_mask].cpu().numpy()
    n_pos = max((y_train == 1).sum(), 1)
    n_neg = max((y_train == 0).sum(), 1)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_weight.item()], dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    # NeighborLoader for scalable minibatch training on large graphs.
    train_idx = data_base.train_mask.nonzero(as_tuple=False).view(-1)
    train_loader = NeighborLoader(
        data_base,
        input_nodes=train_idx,
        num_neighbors=cfg.num_neighbors[:cfg.num_layers],
        batch_size=cfg.batch_size,
        shuffle=True,
    )

    best_state = None
    best_val = -np.inf
    best_epoch = -1
    wait = 0

    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        total_nodes = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits = model(batch.x, batch.edge_index)
            out = logits[:batch.batch_size]
            yb = batch.y[:batch.batch_size]
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * int(batch.batch_size)
            total_nodes += int(batch.batch_size)

        avg_loss = total_loss / max(total_nodes, 1)
        eval_m = evaluate_fullgraph(model, data_base)
        val_roc = eval_m["val_roc_auc"] if not np.isnan(eval_m["val_roc_auc"]) else -np.inf

        if val_roc > best_val:
            best_val = val_roc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d} | loss={avg_loss:.5f} | "
                f"val_roc={eval_m['val_roc_auc']:.4f} | val_auprc={eval_m['val_auprc']:.4f}"
            )

        if wait >= cfg.patience:
            print(f"Early stopping at epoch {epoch}. Best epoch={best_epoch}, best val ROC-AUC={best_val:.4f}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    final_m = evaluate_fullgraph(model, data_base)
    final_m["best_epoch"] = best_epoch
    final_m["best_val_roc_auc"] = best_val
    final_m["train_seconds"] = time.time() - t0
    return model, final_m
```

