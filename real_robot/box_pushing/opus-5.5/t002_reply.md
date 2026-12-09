HYPOTHESIS: unknown

COLUMNS.md shows the robot logs carry the full command path: push-policy action, velocity limit, arm-control network, SDK command and the measured state. Any difference between them could point to the gap. I will now read edit_rules.json and rollout_labels.csv, and list the arrays in both npz files. That gives an overview of outcomes, phase timings and data layout before I dig into individual rollouts. I also want to see which phases the target rollouts reach (near_box, moving, at_goal), so I know where they fail.

```python
print(open('/data/edit_rules.json').read())
lab = pd.read_csv('/data/rollout_labels.csv')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(lab.columns.tolist())
print(lab[lab.file.str.contains('target')].to_string())
print(lab[lab.file.str.contains('train')].head(16).to_string())
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print({k: tr[k].shape for k in tr.files})
print({k: tg[k].shape for k in tg.files})
```