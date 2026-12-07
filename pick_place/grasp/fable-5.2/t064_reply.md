HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton, and the release takes about 20 steps instead of 7, so the hand carries the carton 3-7 cm further toward the far edge of the compartment before it drops.

The paths after the open command show the difference directly: in training the hand slows from 11 to about 5 mm/step within 12 steps and settles near x = 0.00-0.03, with the carton gone after 7-8 steps; in the target the hand keeps drifting in -x with the carton still held and is at x = -0.02 to -0.07 when the fingers finally let go 20-24 steps after the command, 2.5-7.5 cm from the compartment edge at -0.095. So the late release shifts the drop point toward the edge, and it fails outright when the command itself is late (seeds 4, 17). The remedy on the gripper side is an open command about 13 steps earlier, so the carton leaves the hand where it does in training. Since a7 ramps down during the carry, I will measure how many steps earlier the command would come if a7 were lowered by a constant amount during the carry, for several amounts, and how consistent that advance is across episodes in both datasets. A tight distribution around 13 steps would make a carry-phase offset a sound release fix; a wide one would call for a different signal.

```python
def open_advance(dd, ls_rows, kappa, min_after=10):
    adv = []
    for _, r in ls_rows.iterrows():
        e = int(np.where(dd['seed'] == r.seed)[0][0]); a7 = dd['PRE'][e, :, 7]; to = int(r.t_open); trv = int(ls_all[(dd is D['tr'], int(r.seed))])
        tn = to
        for t in range(trv + min_after, to + 1):
            if (a7[t:t+3] - kappa < 0).all(): tn = t; break
        adv.append(to - tn)
    return np.array(adv)
ls_all = {}
for _, r in ls_tr.iterrows(): ls_all[(True, int(r.seed))] = int(r.t_rev)
for _, r in ls_tg.iterrows(): ls_all[(False, int(r.seed))] = int(r.t_rev)
Rt = R[R.env == 'train']; Rg = R[R.env == 'target']
print('advance of the open command (steps) if a7 is lowered by kappa during the carry')
for kappa in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
    a = open_advance(D['tr'], Rt, kappa); b = open_advance(D['tg'], Rg, kappa)
    print('kappa=%.1f  train: median %4.1f  p10 %4.1f  p25 %4.1f  p75 %4.1f  p90 %4.1f  share<8: %.2f  share>20: %.2f | target (8 eps): %s' % (kappa, np.median(a), *np.quantile(a, [.1, .25, .75, .9]), (a < 8).mean(), (a > 20).mean(), b.tolist()))
# a7 trajectory before the open command: quantiles across training episodes
offs = [-40, -30, -25, -20, -16, -13, -10, -8, -6, -4, -2, 0, 2, 5, 10, 20, 40]
tab = []
for _, r in Rt.iterrows():
    e = int(np.where(D['tr']['seed'] == r.seed)[0][0]); a7 = D['tr']['PRE'][e, :, 7]; to = int(r.t_open)
    tab.append([a7[min(max(to + k, 0), 499)] for k in offs])
tab = np.array(tab)
print('\ntrain a7 pre-activation at offsets from the open command:')
print(pd.DataFrame(np.quantile(tab, [.1, .25, .5, .75, .9], axis=0), index=['p10', 'p25', 'med', 'p75', 'p90'], columns=offs).round(2).to_string())
# after the release: how negative is a7 for the rest of the episode?
post = []
for _, r in Rt.iterrows():
    e = int(np.where(D['tr']['seed'] == r.seed)[0][0]); a7 = D['tr']['PRE'][e, :, 7]; to = int(r.t_open)
    post.append([np.quantile(a7[to+15:], .5), np.quantile(a7[to+15:], .9), a7[to+15:].max(), (a7[to+15:] > -0.8).mean()])
post = np.array(post)
print('\ntrain, after release (from 15 steps after open cmd to episode end): median a7 %.2f; median of per-episode p90 %.2f; median of per-episode max %.2f; share of steps with a7 > -0.8: %.3f' % (np.median(post[:, 0]), np.median(post[:, 1]), np.median(post[:, 2]), post[:, 3].mean()))
```