HYPOTHESIS: The target gripper actuates more slowly. The fingers' velocity response to the command is ~2.5x weaker (sign coefficient -0.004 vs -0.010 m/s) with a much weaker position restoring term, so the timed close-and-lift sequence mistimes.

The finger model confirms a large change. In training a step's finger velocity responds to the command sign with coefficient -0.0103 and strong position feedback (-0.42). In the target the coefficients are -0.0041 and -0.067: slower and softer. My close-event detector caught early command flickers rather than real grasps, so its averages are not informative. I'll now look directly at the grasp period in matched episodes: seed 7 (succeeds in both) and seeds 9 and 10 (fail only in the target). For each I'll print the gripper command, finger gap, hand-to-carton distance, eef height and carton height every few steps. That will show whether in the target the policy closes, finds the fingers still open, and does something different, e.g. lifts away early, keeps hovering or reopens.

```python
def show(e_t, s, t0, t1, step=4):
    print(f'--- seed {s}: step | TRAIN a7 gap d eefz milkz | TARGET a7 gap d eefz milkz')
    for t in range(t0,t1,step):
        r = tr['obs'][s,t]; g = obs_t[e_t,t]
        dr = np.linalg.norm(r[49:52]-r[7:10]); dg = np.linalg.norm(g[49:52]-g[7:10])
        print(t, '|', f"{tr['actions'][s,t,7]:+.2f} {r[60]-r[61]:.4f} {dr:.3f} {r[51]:.3f} {r[9]:.3f}", '|', f"{act_t[e_t,t,7]:+.2f} {g[60]-g[61]:.4f} {dg:.3f} {g[51]:.3f} {g[9]:.3f}", int(tg['phases'][e_t,t,1]))
seeds=list(tg['seed'])
show(seeds.index(9), 9, 40, 200, 6)
```