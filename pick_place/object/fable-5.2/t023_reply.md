HYPOTHESIS: The target carton is a scaled-down carton (origin 1.9 cm lower, top about 3.8 cm lower); the policy closes its fingers on a timed, velocity-driven schedule with almost no dependence on how far the hand is above the carton (learned where carton height never varied), so on the short carton the fingers clamp the gable or nothing; the missing piece is a close decision that depends on hand height relative to the carton top.

Shifting the relative-z reading alone gives a monotonic but weak and saturating gripper response (a +15 cm perceived shift is needed for -1), and a gain large enough to act as a gate would push the reading far outside the trained range in the back-off phase (relative z 0.15-0.27 m there), so a global input-gain edit looks risky. I am now considering a size-aware close gate (suppress closing until the grip site is a fixed distance below the carton top estimated from the resting carton height). To design and compare candidates I need: the distribution of the raw gripper output in pre-contact aligned states (how much suppression is needed), the policy's behaviour with fully open fingers at lower heights (does it keep descending and stay aligned, does it want to close), and whether tipped cartons are ever recovered in training (what a gate could cost).

```python
# 1) raw gripper output distribution in pre-contact aligned states and in holding states
gA = raw_out(W, Aall.astype(np.float32))[:, 7]
print('aligned pre-contact raw grip percentiles [5,25,50,75,90,95,99,max]:', np.percentile(gA, [5, 25, 50, 75, 90, 95, 99, 100]).round(2))
def phase_out(obs, ph, name):
    o = raw_out(W, obs.reshape(-1, 64)).reshape(obs.shape[0], 500, 8)[:, :, 7]
    g = np.zeros_like(ph[:, :, 1]); g[:, 1:] = ph[:, :-1, 1]     # grasp held before this step
    print(name, 'raw grip while grasp flag: percentiles [1,5,25,50]:', np.percentile(o[g], [1, 5, 25, 50]).round(2), ' frac<0:', (o[g] < 0).mean().round(3))
phase_out(obs_tr, ph_tr, 'train'); phase_out(obs_tg, ph_tg, 'target')
# 2) open-finger aligned states at different heights: does the policy descend, stay aligned, want to close?
def open_fingers(X):
    X = X.copy(); X[:, 60] = 0.04; X[:, 61] = -0.04; X[:, 62:64] = 0.0; return X
for nm, X in [('TRAIN aligned, fingers forced open', Atr), ('TARGET aligned, fingers forced open', Atg)]:
    Xo = open_fingers(X)
    print(nm); print('   eef-milk  grip_raw  frac_close  p90   cmd_dx  cmd_dy  cmd_dz (mm)   a1    a3    a5')
    for h in [0.08, 0.07, 0.06, 0.05, 0.045, 0.04, 0.03, 0.02]:
        d = np.zeros((len(Xo), 3)); d[:, 2] = h - (Xo[:, 51] - Xo[:, 9])
        X2, _, _ = displace(Xo, d); out = raw_out(W, X2.astype(np.float32)); c = cart_cmd(X2, out) * 1000
        print(f'   {h:.3f}    {out[:, 7].mean():+.2f}     {(out[:, 7] > 0).mean():.2f}      {np.percentile(out[:, 7], 90):+.2f}  {c[:, 0].mean():+5.1f}  {c[:, 1].mean():+5.1f}  {c[:, 2].mean():+5.1f}        {np.clip(out[:, 1], -1, 1).mean():+.2f} {np.clip(out[:, 3], -1, 1).mean():+.2f} {np.clip(out[:, 5], -1, 1).mean():+.2f}')
# 3) recoveries from tipped cartons in training
tl = tilt(obs_tr[:, :, 10:14].reshape(-1, 4)).reshape(100, 500)
first_grasp = tr['phase_first_step'][:, 1]
n_tip_before = 0; n_rec = 0
for e in range(100):
    lifted = np.where(obs_tr[e, :, 9] > 0.93)[0]
    tl_end = lifted[0] if len(lifted) else 500
    tipped = np.where((tl[e, :tl_end] > 60) & (obs_tr[e, :tl_end, 9] < 0.86))[0]
    if len(tipped):
        n_tip_before += 1; n_rec += int(tr['success'][e])
print('train episodes where carton lay tipped (>60 deg, low) before any lift:', n_tip_before, ' of which succeeded:', n_rec)
```