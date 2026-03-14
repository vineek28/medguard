# Cell 01 - Setup and Config

```python
# Import core libraries for table processing and graph analytics.
import os
import gc
from itertools import combinations

import numpy as np
import pandas as pd
import igraph as ig
import leidenalg as la

# Set pandas display options for easier debugging in notebook output.
pd.set_option("display.max_columns", 120)
pd.set_option("display.width", 200)

# Define base paths (RunPod path by default).
BASE_PATH = "/workspace"
PROCESSED_PATH = os.path.join(BASE_PATH, "data", "processed")
RESULTS_PATH = os.path.join(BASE_PATH, "results", "graph_04A_revised")

# Create output folder so every stage can persist artifacts safely.
os.makedirs(RESULTS_PATH, exist_ok=True)

# Define run constants for reproducibility and filtering logic.
TARGET_YEAR = 2023
MIN_NPI_PER_ADDRESS = 2
MAX_NPI_PER_ADDRESS = 10
RANDOM_SEED = 42

print("Setup complete.")
print(f"Processed path: {PROCESSED_PATH}")
print(f"Results path:   {RESULTS_PATH}")
print(f"Target year:    {TARGET_YEAR}")
print(f"Address filter: {MIN_NPI_PER_ADDRESS} to {MAX_NPI_PER_ADDRESS} providers per address")
```

