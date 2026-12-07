HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton (or, for far cartons, the hand keeps pushing down until the fingers arrive and tilts it), and the release takes about 20 steps instead of 7, so the carton is carried 3-7 cm further before it drops.

Shaping the offset by finger opening again fails to beat the plain offset: on training arm states all variants put 62-70% of arrivals in the training window, and the plain +0.7 and +0.8 are at 70%; on the 18 usable target arm states +0.7 gives 67% in window (11% late, 22% early) and +0.8 gives 61% (6% late, 33% early). So I settle on a plain offset of +0.7 for the approach and -2.5 after the phase switch. One interaction still needs checking before I save anything: at the arm reversal the phase units switch and the gripper output drops by 3.2 in total (from +0.7 to -2.5) just when the slow fingers are finishing their closure. I will run the replay through the reversal and count open commands in the 15 steps around and after it, for the original and edited weights on both training and target arm states, and look at the lowest edited a7 values there. If the edited policy issues open commands in that window in more than a few percent of states, the hold-phase reduction must be smaller or start later.

```python
def post_rev_check(Wd, dd, eps, trev, label):
    T = int(trev.max()) + 16
    Ws, A7, ARM = replay(Wd, dd, eps, T)
    neg = []; amin = []; run = []; wend = []
    for i in range(len(eps)):
        seg = A7[i, trev[i]-2:trev[i]+13]
        neg.append((seg < 0).sum()); amin.append(seg.min())
        # longest run of open commands
        r_ = 0; best = 0
        for x in seg:
            r_ = r_ + 1 if x < 0 else 0; best = max(best, r_)
        run.append(best); wend.append(Ws[i, trev[i]+12])
    neg = np.array(neg); run = np.array(run)
    print('%-34s open commands in [rev-2, rev+12]: mean %.2f, share of states with any %.2f, with a run >=3: %.2f | min a7 in window: p10 %.2f median %.2f | simulated opening 12 steps after reversal (no carton in model): median %.1f mm'
          % (label, neg.mean(), (neg > 0).mean(), (run >= 3).mean(), np.quantile(amin, .1), np.median(amin), np.median(wend)))
    return neg, run
Wc = edit_combined(W, 0.7, 2.5)
for nm, dd, eps, trev in [('train states', D['tr'], eps_v, trev_v), ('target states', D['tg'], eps_g, trev_g)]:
    post_rev_check(W, dd, eps, trev, nm + ' / original')
    for kappa in [2.0, 2.5, 3.0]:
        post_rev_check(edit_combined(W, 0.7, kappa), dd, eps, trev, nm + f' / edit d0.7 k{kappa}')
# on RECORDED states (no replay): hold phase from reversal+1 to 25 steps before the original open command
for nm, dd, Rsub, key in [('train', D['tr'], Rt, True), ('target', D['tg'], Rg, False)]:
    v0, v1 = [], []
    for _, r in Rsub.iterrows():
        e = int(np.where(dd['seed'] == r.seed)[0][0]); trv = ls_all[(key, int(r.seed))]; to = int(r.t_open)
        if to - 25 <= trv + 1: continue
        a_old = dd['PRE'][e, trv+1:to-25, 7]; a_new = a7_of(Wc, dd, e)[trv+1:to-25]
        v0.append(a_old.min()); v1.append([a_new.min(), (a_new < 0).sum(), len(a_new)])
    v1 = np.array(v1)
    print('%s recorded hold phase: original min a7 median %.2f (p10 %.2f); edited min a7 median %.2f (p10 %.2f); episodes with any open command %d of %d; open-command steps %d of %d'
          % (nm, np.median(v0), np.quantile(v0, .1), np.median(v1[:, 0]), np.quantile(v1[:, 0], .1), (v1[:, 1] > 0).sum(), len(v1), v1[:, 1].sum(), v1[:, 2].sum()))
```