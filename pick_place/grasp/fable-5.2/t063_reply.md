HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton, and the release takes about 20 steps instead of 7, shifting the drop point toward the far edge of the compartment.

The release numbers are clear: the lag from open command to the fingers letting go is 7 steps in training (6-8) and 20 in the target (18-22), exactly what the slower integrator predicts for a saturated command (1.15/0.059 = 19.5 steps against 6.3). The hand moves about 11 mm/step at the open command, yet the six carried target successes end only about 2 cm further toward the -x edge than training (median end x -0.027 against -0.004), so the hand must slow or stop over the compartment; seeds 4 and 17 are different, there the open command itself came late (carton already at x = -0.04 to -0.06 after an unusually long, slow carry with a tilted carton). I need to see the hand's path after the open command to judge how much the release timing matters and how far it can safely be advanced. I will print the carton and hand positions at fixed offsets after the open command for target and training episodes. If the hand settles over the compartment, the late release is mostly benign and the release edit can be modest; if it keeps travelling, the open command must be advanced by the full 13 steps.

```python
def path_after_open(dd, e, to, offs=(-12, -6, 0, 4, 8, 12, 16, 20, 24, 30, 40)):
    o = dd['obs'][e]; out = []
    for k in offs:
        t = min(to + k, 499)
        out.append('%+d:(%.3f,%.3f,%.2f|w%.0f)' % (k, o[t, 49], o[t, 50], o[t, 51], dd['width'][e, t]))
    return '  '.join(out)
print('hand (grip site) x, y, z and finger opening at offsets from the open command')
print('TARGET:')
for _, r in R[R.env == 'target'].iterrows():
    e = int(np.where(D['tg']['seed'] == r.seed)[0][0]); print(' seed %2d %s  %s' % (r.seed, 'OK ' if r.succ else 'FAIL', path_after_open(D['tg'], e, int(r.t_open))))
print('TRAIN (same seeds):')
for _, r in R[(R.env == 'train') & R.seed.isin(R[R.env == 'target'].seed)].iterrows():
    e = int(np.where(D['tr']['seed'] == r.seed)[0][0]); print(' seed %2d %s  %s' % (r.seed, 'OK ' if r.succ else 'FAIL', path_after_open(D['tr'], e, int(r.t_open))))
# hand speed profile around the open command (median over episodes), mm/step
for nm, dd in [('train', D['tr']), ('target', D['tg'])]:
    prof = []
    for _, r in R[R.env == nm].iterrows():
        e = int(np.where(dd['seed'] == r.seed)[0][0]); o = dd['obs'][e]; to = int(r.t_open)
        sp = 1000*np.linalg.norm(np.diff(o[to-20:to+41, 49:52], axis=0), axis=1)
        if len(sp) == 60: prof.append(sp)
    prof = np.median(np.array(prof), 0)
    print(nm, 'median hand speed (mm/step) at offsets -20..+40 step 4:', np.round(prof[::4], 1))
# hand position (median) where it comes to rest after the release, training
endx = [D['tr']['obs'][int(np.where(D['tr']['seed'] == r.seed)[0][0]), min(int(r.t_open) + 40, 499), 49:52] for _, r in R[R.env == 'train'].iterrows()]
print('train: hand position 40 steps after open cmd (median x,y,z):', np.round(np.median(np.array(endx), 0), 3))
```