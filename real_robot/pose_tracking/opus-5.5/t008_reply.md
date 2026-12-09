HYPOTHESIS: The robot command path (10 Hz SDK trajectory commands of 0.2 s duration to an extrapolated reference, plus real-arm latency) produces an effective lag and tracking dynamics different from training (0.04 s delay, then a 500 Hz reference tracked by a stiff PD with Kp 150–200 and Kd 4), so the policy overshoots or oscillates near the goal.

Training and robot share the hold gate, filter and reference generator. Training puts a 0.04 s delay line before the reference and tracks it at 500 Hz with PD. The robot has no delay line in the wrapper, but it sends `predict(0.2)` of the reference only every 5th step as a 0.2 s SDK trajectory. The observation terms are identical; the robot's angular velocity comes from SDK odometry, rotated. Now I will load both npz files and the labels and compare basic outcomes: rollout lengths, minimum distance, whether `near` and `holding` were ever reached, and how distance evolves. That will tell me whether target failures are oscillations or overshoots near the goal (pointing to a timing/dynamics cause) or failures to approach (pointing to something else, such as an observation offset).

```python
import numpy as np, pandas as pd
tr = dict(np.load('/data/train_rollouts.npz', allow_pickle=True))
tg = dict(np.load('/data/target_rollouts.npz', allow_pickle=True))
print({k:(v.shape, v.dtype) for k,v in tr.items()})
print({k:(v.shape, v.dtype) for k,v in tg.items()})
lab = pd.read_csv('/data/rollout_labels.csv')
print(lab[lab.file.str.contains('target')].to_string())
print(lab[lab.file.str.contains('train')].head(8).to_string())
print(lab[lab.file.str.contains('train')].label.value_counts(), lab[lab.file.str.contains('train')].end_reason.value_counts())
```