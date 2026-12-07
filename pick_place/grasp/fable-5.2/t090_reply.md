HYPOTHESIS: The target environment's gripper actuates about 3x slower (finger closing/opening ~2 mm/step instead of ~7), so the fingers are still 15-25 mm too wide when the arm starts its timed lift (no grasp, carton tipped) and the release finishes ~13 steps late (carton carried past the compartment edge).

The screen pins down the leak. Units 74 and 180 are active in the approach in a share of states (95th percentile +0.99 and +0.83), while units 76 and 2 stay at -0.99 throughout the approach (99th percentile -0.95) and reach +0.92 and +0.99 in the last 10 steps before the open command. Unit 76 also flips back after the release (-0.76), so its contribution vanishes there. Both already feed the gripper output with the opening sign (W2[7] = -0.015 and -0.079), so strengthening them amplifies the policy's own "nearing the compartment, open" pathway and does not introduce a new one. I will rebuild the release advance on units 2 and 76 only and re-run the release, grasp-coordination and post-release checks for several kappa. Confirmation would be the approach offset staying at +0.70 (no leak), an advance of 8-13 steps with none far above 13, and no added close commands after release.

```python
C2_units, sC2 = [2, 76], [1.0, 1.0]
def build(delta, kappa, cu=C2_units, cs=sC2):
    Wn = edit_approach(W0d, delta)
    if kappa > 0: Wn = edit_release_progress(Wn, kappa, units=cu, signs=cs)
    return Wn
def post_release_cmds(Wd, label):
    out = []
    for nm, dd, Rsub, key, lag in [('train', D['tr'], Rt, True, 7), ('target', D['tg'], Rg, False, 20)]:
        fr_new, fr_old, runs = [], [], []
        for _, r in Rsub.iterrows():
            e = int(np.where(dd['seed'] == r.seed)[0][0]); to = int(r.t_open)
            a_new = a7_of(Wd, dd, e)[to+lag+3:to+lag+120]; a_old = dd['PRE'][e, to+lag+3:to+lag+120, 7]
            fr_new.append((a_new > 0).mean()); fr_old.append((a_old > 0).mean())
        out.append('%s: share of close cmds after release %.3f (orig %.3f)' % (nm, np.mean(fr_new), np.mean(fr_old)))
    print('  post-release  ' + ' | '.join(out))
for kp in [1.5, 2.0, 2.5, 3.0]:
    Wd_ = build(0.7, kp); nm_ = 'app0.7 + units{2,76} k%.1f' % kp
    print(nm_); release_eval(Wd_, nm_); post_release_cmds(Wd_, nm_)
    post_rev_check2(Wd_, D['tr'], eps_v, trev_v, gw_v, 'train states / k%.1f' % kp)
print('approach-only'); post_release_cmds(build(0.7, 0), 'app0.7'); print('bias-only'); post_release_cmds(edit_bias(W0d, 0.7), 'bias')
```