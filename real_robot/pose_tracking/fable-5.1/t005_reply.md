HYPOTHESIS: unknown (leading candidate: the real arm receives 0.2 s trajectory commands at only 10 Hz, so it lags the policy's reference far more than the 0.04 s delay / 0.10 s tracking it was trained with)

The controller sends the arm command only every 5th policy step (10 Hz), as a single-point 0.2 s trajectory of the reference predicted 0.2 s ahead; the SDK then interpolates toward it. That is a very different actuation path from training (reference tracked every 2 ms with tau 0.10 s). I will now load the rollout files, confirm the loop timing from the logs, and compare the fingertip-to-goal distance traces of target vs training rollouts, plus look at the step-test latency data. Confirmation: target rollouts show the arm lagging the reference by well over 0.1 s and the policy's fingertip trajectory oscillating/overshooting around the goal, while training rollouts settle.

```python
import numpy as np, pandas as pd
tr = np.load('/data/train_rollouts.npz', allow_pickle=True)
tg = np.load('/data/target_rollouts.npz', allow_pickle=True)
print("train keys:", list(tr.keys()))
print("target keys:", list(tg.keys()))
print("OBS_FIELDS:", {k:(v.start,v.stop) for k,v in OBS_FIELDS.items()})
print("train len:", tr['length'], "\nsuccess:", tr['success'].sum(), "end_reason:", np.unique(tr['end_reason'], return_counts=True))
print("target len:", tg['length'], "\nsuccess:", tg['success'].sum(), tg['goal_id'], tg['chain'])
print("target t diffs (median, max) per rollout:")
for e in range(len(tg['length'])):
    L = tg['length'][e]; t = tg['t'][e,:L]
    d = np.diff(t)
    print(e, tg['goal_id'][e], L, f"dur={t[-1]:.2f}s med_dt={np.median(d)*1000:.1f}ms p95={np.percentile(d,95)*1000:.1f}ms max={d.max()*1000:.1f}ms")
# latency test
lat = pd.read_csv('/data/robot_checks/arm_latency.csv')
print(lat.head()); print(lat.describe())
```