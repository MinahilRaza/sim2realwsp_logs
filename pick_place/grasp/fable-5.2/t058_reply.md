HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper (late for far cartons, throttled by the width regulator for the others), so at the arm reversal the fingers are still well above carton width, the lifting hand tips the carton, and the release is late for the same reason.

In training the fingers reach grasp width within -3 to +6 steps of the arm reversal in all but one episode, and arriving 1-6 steps early is associated with only slightly lower success (82-90% against 100% for arrival at the reversal), so the edit may err a few steps early but I have no evidence beyond 6 steps. The training opening trajectory itself is nearly feasible for the slow gripper in the median episode (26 mm above grasp width 15 steps before reversal, against 35 mm reachable at 2.36 mm/step), and clearly infeasible in the late-closing tail (36 mm above at 10 steps, 25 mm at 5 steps). Now I use the replay on all training initial states to get the baseline picture by carton position (predicted gap between opening and grasp opening at the reversal with the slow gripper), and to see what a plain output offset of several strengths would do, including how early the fingers would arrive and how narrow they would be when the pads reach the carton top. This sets the reference numbers that any better-targeted edit must beat.

```python
import copy
valid = ls_tr[(ls_tr.t_rev >= 50) & ls_tr.grasp_w.notna()].copy()
eps_v = valid.ep.values.astype(int); trev_v = valid.t_rev.values.astype(int); gw_v = valid.grasp_w.values
grp_v = pd.cut(valid.mx, [-1, 0.06, 0.146, 1], labels=['near', 'mid', 'far']).values
TMAX = int(trev_v.max()) + 6
def eval_edit(Wd, label, verbose=True, a_floor=True):
    Ws, A7s, ARMs = replay(Wd, D['tr'], eps_v, TMAX, w_floor=gw_v if a_floor else None)
    idx = np.arange(len(eps_v))
    gap0 = Ws[idx, trev_v] - gw_v
    w15 = Ws[idx, trev_v - 15]; w10 = Ws[idx, trev_v - 10]
    # arrival: steps before reversal at which the simulated opening first comes within 3 mm of the grasp opening (negative = after)
    karr = np.full(len(eps_v), -6.0)
    for i in idx:
        hit = np.where(Ws[i, :trev_v[i] + 6] <= gw_v[i] + 3)[0]
        if len(hit): karr[i] = trev_v[i] - hit[0]
    # arm side effect: largest change of the arm pre-activations (clipped actions) relative to recorded training actions before the reversal
    darm = np.array([np.abs(np.clip(ARMs[i, :trev_v[i]-1], -1, 1) - np.clip(D['tr']['PRE'][eps_v[i], :trev_v[i]-1, :7], -1, 1)).max() for i in idx])
    res = pd.DataFrame(dict(grp=grp_v, gap0=gap0, w15=w15, w10=w10, karr=karr, darm=darm, seed=valid.seed.values))
    if verbose:
        s = res.groupby('grp', observed=True).agg(n=('gap0', 'size'), gap0_med=('gap0', 'median'), gap0_p90=('gap0', lambda x: x.quantile(.9)), ok5=('gap0', lambda x: (x <= 5).mean()),
                                                 ok10=('gap0', lambda x: (x <= 10).mean()), w15_p10=('w15', lambda x: x.quantile(.1)), w15_med=('w15', 'median'),
                                                 karr_med=('karr', 'median'), karr_p90=('karr', lambda x: x.quantile(.9)), early7=('karr', lambda x: (x > 6).mean()))
        tot = pd.DataFrame(dict(n=len(res), gap0_med=res.gap0.median(), gap0_p90=res.gap0.quantile(.9), ok5=(res.gap0 <= 5).mean(), ok10=(res.gap0 <= 10).mean(), w15_p10=res.w15.quantile(.1),
                                w15_med=res.w15.median(), karr_med=res.karr.median(), karr_p90=res.karr.quantile(.9), early7=(res.karr > 6).mean()), index=['ALL'])
        print(f'--- {label}'); print(pd.concat([s, tot]).round(2).to_string())
    return res
base = eval_edit(W, 'slow gripper, ORIGINAL weights (gap0 = opening minus grasp opening at reversal, mm; karr = finger arrival in steps before reversal)')
for delta in [0.3, 0.6, 1.0]:
    Wd = copy.deepcopy(W); Wd['b2'] = W['b2'].copy(); Wd['b2'][7] += delta
    eval_edit(Wd, f'slow gripper, gripper output offset +{delta}')
# reference: the same replay with the FAST (training) gripper model and original weights
Wsf, _, _ = replay(W, D['tr'], eps_v, TMAX, s=S_TR, beta=B_TR, gamma=G_TR, w_floor=gw_v)
print('reference, fast gripper model + original weights: gap0 median %.1f, p90 %.1f, share<=5mm %.2f' % (np.median(Wsf[np.arange(len(eps_v)), trev_v] - gw_v), np.quantile(Wsf[np.arange(len(eps_v)), trev_v] - gw_v, .9), np.mean(Wsf[np.arange(len(eps_v)), trev_v] - gw_v <= 5)))
```