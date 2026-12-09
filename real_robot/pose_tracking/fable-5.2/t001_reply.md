HYPOTHESIS: unknown

Nothing has been run yet, so I have no result to interpret. I will start with `/data/COLUMNS.md`, as the task instructs, and list the contents of `/data` to see which logs, code and checks are available. I will also print the rollout labels to see how the 20 target rollouts ended and how long they ran. No hypothesis exists to confirm or refute until I have compared the target command path and timing with the training side.

```python
import os, numpy as np, pandas as pd

print(open('/data/COLUMNS.md').read())

print('\n=== FILE TREE ===')
for root, dirs, files in os.walk('/data'):
    dirs.sort()
    for f in sorted(files):
        p = os.path.join(root, f)
        print(f'{os.path.getsize(p):>12d}  {p}')

print('\n=== ROLLOUT LABELS (target rows) ===')
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.columns.tolist())
print(lab[lab['file'].astype(str).str.contains('target')].to_string())
print('\n=== ROLLOUT LABELS (first 8 training rows) ===')
print(lab[~lab['file'].astype(str).str.contains('target')].head(8).to_string())
```