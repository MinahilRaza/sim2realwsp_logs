HYPOTHESIS: the 4.6 Hz limit cycle is a velocity-feedback instability of the policy's high-pass velocity readout (newest-frame-dominated, sign-alternating weights across the 6 history frames) with the SDK follower's extra high-frequency lag; the sim plant's stiff second-order joints kept the loop just inside its margin

The rebuilt sim control agrees with 21/25 recorded outcomes but still shows a residual oscillation (final speed 0.07 vs 0.03 recorded), i.e. the surrogate is somewhat pessimistic about stability in both environments; I will therefore use it comparatively (edit vs. original, same plant) rather than as an absolute predictor. Now I implement the edit families on W0's velocity input columns — A: scale joint-velocity and tip-velocity columns by α; B: moving-average readout (each velocity channel's six frame weights replaced by their mean, preserving the DC gain); C: B plus α — and compare their frequency gains and closed-loop behaviour on target initial states with the real-plant model (latency 1 and 2) and on training initial states with the sim control. Confirmation: a candidate that removes the oscillation under the real-plant model (final speed < 0.2 m/s, distance < 0.05 m) while keeping or improving the sim-control outcomes; both environments' numbers will be reported for each candidate.

```python
W0o = load_original('W0')
def edit_velocity_columns(alpha=1.0, average=False, include_f1x=True, include_tipv=True, W0base=None):
    W0n = (W0o if W0base is None else W0base).copy()
    nj = 7 if include_f1x else 6
    for j in range(nj):
        cols = [qd_cols[k][j] for k in range(6)]
        if average: W0n[:, cols] = W0n[:, cols].mean(1, keepdims=True)
        W0n[:, cols] *= alpha
    if include_tipv:
        for c in range(3):
            cols = [tv_cols[k][c] for k in range(6)]
            if average: W0n[:, cols] = W0n[:, cols].mean(1, keepdims=True)
            W0n[:, cols] *= alpha
    return W0n
def with_W0(W0n):
    Wn = {k: v.copy() for k,v in current_weights().items()}; Wn['W0'] = W0n; return Wn
cands = {'orig': with_W0(W0o), 'A0.5': with_W0(edit_velocity_columns(0.5)), 'A0.25': with_W0(edit_velocity_columns(0.25)),
         'B': with_W0(edit_velocity_columns(1.0, average=True)), 'C0.5': with_W0(edit_velocity_columns(0.5, average=True))}
tg_idx = [1,2,3,5,6,7]; tr_idx = list(range(1,100,8))
results = {}
for name, Wn in cands.items():
    rows=[]
    for e in tg_idx:
        o0,q0,qd0,ri,gb = target_init(e)
        for lat in [1,2]:
            r = run_loop2(Wn, o0,q0,qd0,ri,gb, plant='real', latency=lat); rows.append(('real',e,lat,r['success'],r['dist'][-50:].mean(),r['dist'][-50:].max(),r['spd'][-50:].mean(),r['spd'][-50:].max()))
    for e in tr_idx:
        o0,q0,qd0,ri,gb = train_init(e)
        r = run_loop2(Wn, o0,q0,qd0,ri,gb, plant='sim'); rows.append(('sim',e,0,r['success'],r['dist'][-50:].mean(),r['dist'][-50:].max(),r['spd'][-50:].mean(),r['spd'][-50:].max()))
    results[name]=rows
    real = [x for x in rows if x[0]=='real']; sim=[x for x in rows if x[0]=='sim']
    print(f"{name:6s} REAL: succ {sum(x[3] for x in real)}/{len(real)} mean final d {np.mean([x[4] for x in real]):.3f} mean spd {np.mean([x[6] for x in real]):.2f} max spd {np.max([x[7] for x in real]):.2f} | "
          f"SIM: succ {sum(x[3] for x in sim)}/{len(sim)} (recorded {sum(bool(tr['success'][e]) for e in tr_idx)}) mean final d {np.mean([x[4] for x in sim]):.3f} mean spd {np.mean([x[6] for x in sim]):.2f}")
```