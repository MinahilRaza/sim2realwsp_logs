HYPOTHESIS: The real arm command path adds a delay and distortion that the policy was not trained for: about 40-50 ms dead time on each SDK command, on top of 10 Hz sending of a 0.2 s trajectory with a 0.2 s lookahead.

The step test shows the real joint starts moving about 40-65 ms after a command and reaches 90% of a step at about 0.11 s (0.1 s trajectory) or 0.19 s (0.2 s trajectory). So one command behaves like a short dead time followed by the requested trajectory time, with no overshoot. Next I will measure the end-to-end lag from reference to joint position in the robot logs and in training, plus loop timing, send intervals, hold-gate activity and the failure pattern (distance and speed over time). If the real lag from `arm_ref_q` to `arm_q` is much larger than in training and the fingertip oscillates, that supports the hypothesis.

```python
import numpy as np, pandas as pd, glob, os
tr = dict(np.load('/data/train_rollouts.npz', allow_pickle=True))
tg = dict(np.load('/data/target_rollouts.npz', allow_pickle=True))
print({k:(v.shape, v.dtype) for k,v in tr.items()})
print({k:(v.shape, v.dtype) for k,v in tg.items()})
print(tg['length'], tg['goal_id'], tg['chain'], tg['end_reason'])
print(OBS_FIELDS)
files = sorted(glob.glob('/data/robot_logs/policy_debug_*.csv'))
logs = [pd.read_csv(f, low_memory=False) for f in files]
for i,(f,L) in enumerate(zip(files,logs)):
    L = L[L.policy_ran==1]
    dt = np.diff(L.loop_t.values)
    st = L.sent_arm_t.values
    new = np.r_[True, np.diff(st)!=0]
    sdt = np.diff(st[new])
    print(i, len(L), f"loop dt mean {dt.mean():.4f} med {np.median(dt):.4f} p90 {np.percentile(dt,90):.4f} max {dt.max():.3f} | send dt med {np.median(sdt):.3f} mean {sdt.mean():.3f} | dur {np.unique(L.sent_arm_duration)} | hold frac {L.hold_held.mean():.2f} | t_len {L.loop_t.values[-1]-L.loop_t.values[0]:.2f} tlen_npz {tg['t'][i,tg['length'][i]-1]:.2f} rows {tg['length'][i]}")
```