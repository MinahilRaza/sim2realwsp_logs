HYPOTHESIS: The target controller is weaker and delayed (kp ≈ 20 vs 50, 2-step action delay), so the arm runs at ~0.72× speed; the policy reads joint velocity as a progress/phase cue, so in the target it mis-times the grasp (fingers pre-close too early, toppling or missing the carton) and releases too early along the carry arc (carton ~2 cm further in +x, on the compartment's x = 0.10 divider), making the marginal placement fail.

The swap attribution at the target release states shows the early release is also a velocity-reading effect: substituting training-scale velocities raises pre7 by +0.55, which is essentially the whole gap between the target release states (−0.08) and matched training carry-hold states (+0.50); all other groups contribute ≤ 0.16. The rescale raises pre7 at those states to +0.22, but on the recorded states the release only moves 1–3 steps later, because after the original release the recorded carton fields (relative pos, finger state) change and no longer represent a held carton. I will therefore build counterfactual "still holding" observations for the steps after the original release (arm state as recorded, carton/finger fields frozen as at the release step, carton position tied to the hand) and find where the edited policy's pre7 crosses zero, converting that to carton x/yaw at release; training carry trajectories give the reference profile of pre7 against yaw. If the edited zero crossing lands near the training release yaw (~81°) and x ≈ 0.08, the single rescale also corrects the placement drift.

```python
def frozen_hold_obs(o, t0, T=14):
    oo = o[t0:t0+T].copy()
    off = o[t0,7:10]-o[t0,49:52]           # carton rel to hand in world at release
    oo[:, 7:10] = oo[:, 49:52] + off      # carton moves with hand
    for s in [slice(0,3), slice(3,7), slice(10,14), slice(60,62), slice(62,64)]:
        oo[:, s] = o[t0, s]               # relative pos/quat (gripper frame), carton quat, finger state frozen
    return oo
print('ep | orig rel t, x, yaw | edited zero-crossing (frozen-hold): t, x, yaw | (orig policy on frozen-hold: t)')
for _,r in dtg.iterrows():
    e=int(r.ep); t0=int(r.t); o=tg['obs'][e]
    oo = frozen_hold_obs(o, t0)
    pe = pre7(W, oo); po = pre7(Wo, oo)
    ze = np.where(pe<0)[0]; zo = np.where(po<0)[0]
    te = t0+ze[0] if len(ze) else -1; to = t0+zo[0] if len(zo) else -1
    xs = oo[:,7]; 
    print(f'{e:2d} | {t0:3d} {o[t0,7]:+.3f} {np.degrees(yaw_site(o[t0])):5.1f} | {te:3d} {(xs[ze[0]] if len(ze) else np.nan):+.3f} {np.degrees(yaw_site(oo[ze[0]])) if len(ze) else np.nan:5.1f} | {to:3d}   pre7 edit seq: {np.round(pe[:8],2)}')
# reference: training pre7 profile vs yaw during carry-hold (held, before release)
ys=[]; ps=[]
for e in range(100):
    fs=tr['phase_first_step'][e]
    if fs[2]<0: continue
    rr = dtr[dtr.ep==e]
    if len(rr)==0: continue
    t0=int(rr.t.iloc[0]); o=tr['obs'][e]
    for t in range(max(fs[2],t0-25), t0+1):
        ys.append(np.degrees(yaw_site(o[t]))); ps.append(pre7(Wo,o[t])[0])
ys=np.array(ys); ps=np.array(ps)
for lo in range(60,96,5):
    m=(ys>=lo)&(ys<lo+5)
    if m.sum()>5: print(f'train carry yaw {lo}-{lo+5}: n={m.sum():3d} pre7 mean {ps[m].mean():+.2f}  P(a7<0) {(ps[m]<0).mean():.2f}')
```