HYPOTHESIS: The real arm command path adds a delay and distortion that the policy was not trained for: commands go out only every 5th loop step (10 Hz) as a 0.2 s trajectory towards a 0.2 s-ahead reference prediction, executed by the robot with its own latency.

The training excerpts model the arm as: policy at 50 Hz, a 0.04 s delay in the training rollouts (0 to 0.2 s in PPO), the acceleration-limited reference updated every 2 ms, and stiff PD joints with gravity compensation. None of that includes the 10 Hz trajectory commands or the lookahead used on the robot. Next I will analyse the real arm step test to measure the real command-to-motion response, since it gives the dead time and rise shape of a single SDK trajectory command. A dead time plus rise well beyond what the simulated PD arm does would support the hypothesis; an immediate response would point elsewhere.

```python
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
df = pd.read_csv('/data/robot_checks/arm_latency.csv')
print(df.head(20)); print(df.shape, df.duration.unique(), df.repeat.unique())
for (d, r), g in df.groupby(['duration','repeat']):
    t = g.t_rel_s.values; s = g.step_fraction.values
    def cross(th):
        idx = np.where(s>=th)[0]
        return t[idx[0]] if len(idx) else np.nan
    print(f"dur {d} rep {r}: n={len(g)} dt_med={np.median(np.diff(t)):.4f} t5={cross(0.05):.3f} t10={cross(0.1):.3f} t50={cross(0.5):.3f} t90={cross(0.9):.3f} max={s.max():.3f} end={s[-1]:.3f} tend={t[-1]:.2f}")
fig, ax = plt.subplots(1,2, figsize=(14,5))
for i,d in enumerate(sorted(df.duration.unique())):
    for r,g in df[df.duration==d].groupby('repeat'):
        ax[i].plot(g.t_rel_s, g.step_fraction)
    ax[i].set_title(f'duration {d}')
    ax[i].axvline(d, ls='--', c='k')
plt.savefig('/work/latency.png', dpi=80)
g = df[(df.duration==0.2)&(df.repeat==df.repeat.min())]
print(g.iloc[::3][['t_rel_s','step_fraction']].to_string())
```