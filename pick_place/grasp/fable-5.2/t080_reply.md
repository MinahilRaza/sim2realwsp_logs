HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton (or, for far cartons, the hand keeps pushing down until the fingers arrive and tilts it), and the release takes about 20 steps instead of 7, so the carton is carried 3-7 cm further before it drops.

The check shows a possible interaction: in the replay the edited policy issues at least one open command in the 15 steps around the reversal in 36% of training states and 25% of target states (original: about 1% and 0%), although on the recorded hold phases it is rare (5 of 1500 steps in training, 3 of 294 in the target). I suspect the replay exaggerates this because it had no carton in it during that window: the simulated fingers close on to 20-30 mm, and the policy's own width feedback then lowers a7 by about 1.5 more than it would with the fingers stopped at 46 mm. I will repeat the check with the fingers stopped at each episode's grasp opening. If open commands near the reversal then fall to a few percent, the edit is safe as designed; if they remain frequent, I will move the hold-phase reduction onto units that switch on later in the carry.

```python
def post_rev_check2(Wd, dd, eps, trev, gw, label, s=S_TG, beta=B_TG, gamma=G_TG):
    T = int(trev.max()) + 16
    Ws, A7, ARM = replay(Wd, dd, eps, T, s=s, beta=beta, gamma=gamma, w_floor=gw)
    neg = []; amin = []; run = []; arrive = []
    for i in range(len(eps)):
        seg = A7[i, trev[i]-2:trev[i]+13]
        neg.append((seg < 0).sum()); amin.append(seg.min())
        r_ = 0; best = 0
        for x in seg:
            r_ = r_ + 1 if x < 0 else 0; best = max(best, r_)
        run.append(best)
        hit = np.where(Ws[i, trev[i]-18:trev[i]+13] <= gw[i] + 0.5)[0]; arrive.append(18 - hit[0] if len(hit) else -13)
    neg = np.array(neg); run = np.array(run); arrive = np.array(arrive)
    print('%-36s open cmds in [rev-2, rev+12]: mean %.2f, any: %.2f, run>=3: %.2f | min a7: p10 %.2f med %.2f | fingers on carton by rev+12: %.2f, arrival median %.1f steps before reversal'
          % (label, neg.mean(), (neg > 0).mean(), (run >= 3).mean(), np.quantile(amin, .1), np.median(amin), (arrive > -13).mean(), np.median(arrive)))
for nm, dd, eps, trev, gw in [('train states', D['tr'], eps_v, trev_v, gw_v), ('target states', D['tg'], eps_g2, trev_g2, gw_g2)]:
    post_rev_check2(W, dd, eps, trev, gw, nm + ' / original')
    for kappa in [0.0, 2.0, 2.5, 3.0]:
        post_rev_check2(edit_combined(W, 0.7, kappa), dd, eps, trev, gw, nm + f' / edit d0.7 k{kappa}')
print('fast gripper model (training environment):')
post_rev_check2(W, D['tr'], eps_v, trev_v, gw_v, 'train states / original / fast', s=S_TR, beta=B_TR, gamma=G_TR)
post_rev_check2(edit_combined(W, 0.7, 2.5), D['tr'], eps_v, trev_v, gw_v, 'train states / edit d0.7 k2.5 / fast', s=S_TR, beta=B_TR, gamma=G_TR)
```