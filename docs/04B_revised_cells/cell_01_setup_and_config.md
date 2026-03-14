# Cell 01 - Setup and Config

```python
import os
import gc
import random
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split

from torch_geometric.data import Data, HeteroData
from torch_geometric.loader import NeighborLoader, LinkNeighborLoader
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, HeteroConv

# Reproducibility.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Paths.
BASE_PATH = "/workspace"
GRAPH_04A_PATH = os.path.join(BASE_PATH, "results", "graph_04A_revised")
GRAPH_04B_PATH = os.path.join(BASE_PATH, "results", "graph_04B_revised")
PROCESSED_PATH = os.path.join(BASE_PATH, "data", "processed")
os.makedirs(GRAPH_04B_PATH, exist_ok=True)

# Device.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
print(f"Input 04A path: {GRAPH_04A_PATH}")
print(f"Output 04B path: {GRAPH_04B_PATH}")
```

