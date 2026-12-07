HYPOTHESIS: unknown (context was reset; re-establishing the diagnosis from the data before editing)

The last result (run 40) compared door-open timing and handle-level timing between target and training episodes, but my notes were lost, so I must rebuild the picture. I will first reload both datasets, compute the basic success statistics, and compare matched episodes (same initial state) in training vs target: when the observations first diverge, which fields diverge (door pose, handle angle, hinge, joint positions), and how the rewards/episode returns differ. That tells me what the environment change is (e.g. different door/handle dynamics, offset in pose, different friction) and in which phase of the task the policy fails. I will write the findings into /work/notes.md immediately so they survive another reset.

```python
import numpy as np, pandas as pd, os, json
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab.groupby('file')['label'].value_counts())
print("train success", tr['success'].mean(), "target success", tg['success'].mean())
print("train return", tr['episode_return'].mean(), "target return", tg['episode_return'].mean())
print("matched returns (train vs target) for first 20:")
print(np.c_[tr['episode_return'][:20].round(1), tg['episode_return'].round(1), tr['success'][:20], tg['success']])
# first divergence step per matched episode and which fields
O_tr = tr['obs'][:20]; O_tg = tg['obs']
for i in range(20):
    d = np.abs(O_tr[i]-O_tg[i])
    t0 = np.argmax(d.max(1) > 1e-6)
    big = np.argsort(d[t0])[::-1][:5]
    print(i, "first diverge t=", t0, "fields", [(list(OBS_FIELDS.keys())[[k for k,s in enumerate(OBS_FIELDS.values()) if s.start<=j<s.stop][0]], j, round(d[t0][j],5)) for j in big])
```