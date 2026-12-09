HYPOTHESIS: In the target environment the arm really oscillates around the goal after reaching it. The cause is the different command path (arm commands sent only every ~0.11 s as 0.2 s SDK trajectories to a 0.2 s-ahead predicted reference, plus the real arm's latency), which adds lag the policy's near-goal feedback was not tuned for.

The robot loop runs at a mean period of 21.8 ms. It is slower on each send step because the blocking SDK call takes ~12–20 ms, so the reference generator (which assumes 0.02 s per step) runs about 9% slow in wall time. Arm commands go out every 0.109 s (range 0.103–0.146 s). The hold gate never latched in any target rollout, because the gate needs d < 0.02 m and calm for 0.4 s. Next I will analyse the step test (arm_latency.csv): the dead time before the joint starts moving and the time to reach 50% and 90% of a step, for 0.1 s and 0.2 s trajectory durations. This tells me how the real arm responds to one SDK command. A dead time of tens of ms plus a ramp over the trajectory duration would quantify the extra lag compared with training's PD (Kp 150–200, Kd 4, rise time of a few tens of ms).

```python
lat = pd.read_csv('/data/robot_checks/arm_latency.csv')
print(lat.head(10).to_string()); print(lat.describe().to_string())
for dur, g in lat.groupby('duration'):
    res=[]
    for r, gg in g.groupby('repeat'):
        t=gg.t_rel_s.values; f=gg.step_fraction.values
        def first(th):
            i=np.argmax(f>=th); return t[i] if (f>=th).any() else np.nan
        res.append([first(0.05), first(0.1), first(0.5), first(0.9), first(0.98), f.max(), t.max()])
    res=np.array(res)
    print('duration', dur, 'n', len(res), 't5%% %.3f t10%% %.3f t50%% %.3f t90%% %.3f t98%% %.3f  max frac %.2f  tmax %.2f'%tuple(np.nanmean(res,0)))
    print('   std', np.round(np.nanstd(res,0),3))
```