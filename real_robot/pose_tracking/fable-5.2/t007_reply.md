HYPOTHESIS: The robot's control loop sends the arm command only every 5th policy step (10 Hz) as a 0.2 s trajectory through a blocking SDK call, so the arm responds much later and more slowly than the 0.04 s delay of the training rollouts, and the policy then oscillates around goals it reaches.

The rest of the training code confirms the observation is built identically on both sides (same forward kinematics, same history refill on a new goal, same error scale of 5), and that the training reference generator is the same analytic one integrated at 500 Hz, so the two reference generators should agree. The code reading is done; the hypothesis is still untested against data. Now I will measure it: the step test in `arm_latency.csv` gives the real arm's response time to a single command, and the robot logs give the actual loop period and the interval between sent commands. A measured dead time and rise time well above 0.04 s, or a loop period above 20 ms, would support the hypothesis; a response close to the training delay would refute it.

```python
import glob
lat = pd.read_csv('/data/robot_checks/arm_latency.csv')
print(lat.shape, lat.columns.tolist())
print(lat.groupby('duration')['repeat'].nunique())
# Per duration: time to reach 10/50/90 % of the step, per repeat
rows = []
for (d, r), g in lat.groupby(['duration', 'repeat']):
    g = g.sort_values('t_rel_s')
    t = g['t_rel_s'].values; f = g['step_fraction'].values
    def first_cross(th):
        i = np.where(f >= th)[0]
        return t[i[0]] if len(i) else np.nan
    rows.append(dict(duration=d, repeat=r, n=len(g), t_end=t[-1], dt_poll=np.median(np.diff(t)),
                     t05=first_cross(0.05), t10=first_cross(0.10), t50=first_cross(0.50),
                     t63=first_cross(0.63), t90=first_cross(0.90), fmax=f.max(), f_end=f[-1]))
lt = pd.DataFrame(rows)
print(lt.groupby('duration')[['n','t_end','dt_poll','t05','t10','t50','t63','t90','fmax','f_end']].agg(['mean','std']).round(3).T)

# Loop timing on the robot
files = sorted(glob.glob('/data/robot_logs/policy_debug_*.csv'))
print(len(files))
df0 = pd.read_csv(files[0], low_memory=False)
print(df0.shape)
print([c for c in df0.columns if not c.startswith('onnx.session.in') ][:140])
```