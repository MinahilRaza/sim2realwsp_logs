HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton, and the release takes about 20 steps instead of 7, so the hand carries the carton 3-7 cm further toward the far edge of the compartment before it drops.

Shaping the offset by finger opening does not beat a plain offset: the shaped variants reduce very early closing to about 10% of states but leave only 65-75% within 10 mm at the reversal, and the best shaped one (82% within 10 mm, 21% early) equals the plain +0.6 (80%, 18%). So the approach part stays a plain offset delivered by the phase units, with the strength between 0.6 and 0.8 to be settled by a gripper-speed sweep later. Now the release part. I will build two real variants on the gripper row and score them on the recorded states: (B1) a constant reduction through hold and carry using the same phase units, and (B2) a reduction that switches on during the carry using the carry-progress units 2, 76, 74, 180. For each I measure how many steps earlier the open command comes in the 80 training carries and the 8 target carries, whether a7 would turn negative prematurely during the hold, and whether it stays negative through the 20 steps the slow fingers need to let go. The target is an advance near 13 steps with a spread within about ±5.

```python
C_units = [2, 76, 74, 180]; sC = np.array([+1, +1, -1, -1.0])      # sign in LATE carry
def edit_release_progress(Wd, kappa, units=C_units, signs=sC):
    Wn = {k: np.array(v, copy=True) for k, v in Wd.items()}
    for u, s in zip(units, signs): Wn['W2'][7, u] += -s*kappa/(2*len(units))
    Wn['b2'][7] += -kappa/2
    return Wn
def edit_release_phase(Wd, kappa, units=A_units, signs=sA):          # constant reduction after the phase units have switched (hold, carry, post)
    Wn = {k: np.array(v, copy=True) for k, v in Wd.items()}
    for u, s in zip(units, signs): Wn['W2'][7, u] += s*kappa/(2*len(units))
    Wn['b2'][7] += -kappa/2
    return Wn
def a7_of(Wd, dd, e): return dd['H1'][e] @ np.asarray(Wd['W2'])[7] + float(np.asarray(Wd['b2'])[7])
def release_eval(Wd, label, lag=20):
    res = {}
    for nm, dd, Rsub, key in [('train', D['tr'], Rt, True), ('target', D['tg'], Rg, False)]:
        adv, prem, interr, offs_app = [], [], [], []
        for _, r in Rsub.iterrows():
            e = int(np.where(dd['seed'] == r.seed)[0][0]); trv = ls_all[(key, int(r.seed))]; to = int(r.t_open)
            a_new = a7_of(Wd, dd, e); a_old = dd['PRE'][e, :, 7]
            tn = to
            for t in range(trv + 6, to + 1):
                if (a_new[t:t+3] < 0).all(): tn = t; break
            adv.append(to - tn)
            prem.append((a_new[trv+3:max(to-25, trv+4)] < 0).mean())           # negative commands early in the hold
            win = a_new[tn:min(tn + lag, 500)]; interr.append((win > 0).sum())   # close commands inside the release window (recorded states)
            offs_app.append((a_new - a_old)[trv-30:trv-3].mean())
        adv = np.array(adv)
        res[nm] = adv
        print('  %-6s advance: median %4.1f p10 %4.1f p25 %4.1f p75 %4.1f p90 %4.1f | in [8,18]: %.2f, >20: %.2f, <6: %.2f | early-hold open cmds %.3f | close cmds inside release window (mean count) %.2f | mean change of a7 in approach %+.2f'
              % (nm, np.median(adv), *np.quantile(adv, [.1, .25, .75, .9]), ((adv >= 8) & (adv <= 18)).mean(), (adv > 20).mean(), (adv < 6).mean(), np.mean(prem), np.mean(interr), np.mean(offs_app)))
    print('         target advances per episode (seeds %s): %s' % (Rg.seed.tolist(), res['target'].tolist()))
print('ORIGINAL'); release_eval(W, 'orig')
for kappa in [2.5, 3.0]:
    print(f'B1: constant -{kappa} in hold/carry via phase units'); release_eval(edit_release_phase(W, kappa), 'B1')
for kappa in [3.0, 4.0, 5.0]:
    print(f'B2: -{kappa} switched on by carry-progress units 2,76,74,180'); release_eval(edit_release_progress(W, kappa), 'B2')
print('B2b: -5 switched on by units 2,76 only'); release_eval(edit_release_progress(W, 5.0, [2, 76], np.array([1, 1.0])), 'B2b')
```