# Cell 03 - Create Train/Val/Test Masks

```python
# Stratified split on node labels.
idx_all = np.arange(data.num_nodes)
y_np = data.y.cpu().numpy()

idx_train, idx_temp, y_train, y_temp = train_test_split(
    idx_all, y_np, test_size=0.30, random_state=SEED, stratify=y_np
)
idx_val, idx_test, y_val, y_test = train_test_split(
    idx_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
)

train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
train_mask[idx_train] = True
val_mask[idx_val] = True
test_mask[idx_test] = True

data.train_mask = train_mask
data.val_mask = val_mask
data.test_mask = test_mask

print(f"Train nodes: {int(train_mask.sum()):,}")
print(f"Val nodes:   {int(val_mask.sum()):,}")
print(f"Test nodes:  {int(test_mask.sum()):,}")
```

