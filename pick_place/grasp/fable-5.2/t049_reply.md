HYPOTHESIS: The target gripper actuates ~3.3x slower (finger command integrator step 0.06 instead of 0.2); the policy starts closing only about 5-6 steps before the hand reaches grasp height, but the slow fingers need about 14-16 steps to reach the carton, so the lifting hand tips the carton; the release is late for the same reason.

The approach statistics quantify the gap. In training a7 sits on a plateau near -0.9 until about 28 steps before the arm reversal, creeps up to about -0.5 at 16 steps, crosses zero around 10 steps and exceeds +1.4 at 4 steps; the hand is about 34 mm above its lowest point at 15 steps and 10 mm at 6 steps. For the slow fingers to be at carton width (median 46 mm) at the reversal, closing must begin about 16 steps before it, where a7 is still about -0.5 (spread -0.95 to +0.65 across episodes). So a constant shift of the gripper output would move the start of closing by very different amounts in different episodes, and what limits early closing is the width regulator I noted before. I will now map that regulator: for approach states at each lead time, sweep the finger opening (with zero and with target-like closing velocity) and find the opening at which a7 changes sign, with and without an output offset. If the regulator's set point stays above the carton width until the hand is low, a stronger closing drive is safe; if not, early closing could land the fingers on top of the carton.

```python
def sweep_width(d, ls, ks=(0, 2, 4, 6, 8, 10, 12, 16, 20, 25, 30, 40), widths=np.arange(80, 29, -2.5), fv=0.0):
    rows = []
    for _, r in ls.iterrows():
        if r.t_rev < 50: continue
        e = int(np.where(d['seed'] == r.seed)[0][0]); o = d['obs'][e]
        for k in ks:
            t = int(r.t_rev) - k
            oc = np.repeat(o[t:t+1], len(widths), 0).copy()
            oc[:, 60] = widths/2000.0; oc[:, 61] = -widths/2000.0
            oc[:, 62] = fv; oc[:, 63] = -fv
            p = pre_out(W, oc)
            rows.append(dict(seed=int(r.seed), k=k, a7=p[:, 7], a1=p[:, 1], a3=p[:, 3], mx=o[0, 7], w_act=1000*(o[t, 60]-o[t, 61])))
    return rows, widths
def setpoint(a7, widths, delta=0.0):
    v = a7 + delta
    if v[0] <= 0: return 80.0                      # does not want to close even when fully open
    idx = np.where(v <= 0)[0]
    if len(idx) == 0: return 30.0                  # wants to close at every width in the sweep
    i = idx[0]; return float(widths[i-1] + (widths[i] - widths[i-1]) * v[i-1] / (v[i-1] - v[i]))
for fv, name in [(0.0, 'fingers at rest'), (-0.02, 'fingers closing at target speed (-20 mm/s each)')]:
    sw, widths = sweep_width(tr, ls_tr, fv=fv)
    print(f'\n=== TRAIN states, {name}: width regulator set point (mm) where a7+delta changes sign; 80 = stays open, 30 = closes fully')
    for delta in [0.0, 0.3, 0.6, 1.0]:
        tab = pd.DataFrame([dict(k=s['k'], sp=setpoint(s['a7'], widths, delta)) for s in sw])
        print(f'delta={delta}:'); print(tab.groupby('k').sp.apply(q).unstack().T.round(0).to_string())
    slope = pd.DataFrame([dict(k=s['k'], g=(s['a7'][0] - s['a7'][8])/20.0) for s in sw])
    print('a7 change per mm of closing between 80 and 60 mm (positive = closing lowers the closing drive? sign: a7(80)-a7(60))/20:')
    print(slope.groupby('k').g.median().round(3).to_dict())
```