HYPOTHESIS: The target controller is weaker and delayed (kp ≈ 20 vs 50, 2-step action delay), so the approach/descent runs at ~0.72× speed; the policy's gripper chatter during descent (which in training pre-closes the fingers to about carton width, timed by joint-velocity cues) then has a higher duty cycle and lasts ~40% longer, so the fingers close fully 4–9 cm above the grasp height and topple or miss the carton.

The time courses make the mechanism concrete: in training the descent from dz 0.12 to 0.05 takes ~20 steps with a7 chattering (gripq drifts 0.040→0.032), then at dz ≈ 0.05 pre7 jumps to +6 and the arm stops; in the target the descent is slower with stalls (vz −0.02…−0.3 cm/step), pre7 is positive more often, and gripq runs down to 0.018 at dz 0.095 and 0.004 at dz 0.093 — the hand then hovers at dz 0.09 with closed fingers. The velocity rescale lowers pre7 during the target descent (e.g. +1.51→+0.42, +1.64→+0.88), but since the descent itself stays ~1.4× longer, matching the training duty cycle per height may still over-close the fingers; a somewhat larger scale could compensate, at the cost of side effects elsewhere. I will scan the velocity scale s ∈ {1.0, 1.2, 1.39, 1.6, 2.0, 2.5} and measure, offline, the close duty cycle during the descent on clean target states (fingers still open) versus the training reference, the training commit timing/height, spurious opens during hold/carry, release timing and joint-action changes, to pick a scale with margin but without collateral changes.

```python
def make_W(s):
    Wd = {k: load_original(k).copy() for k in NAMES}
    Wd['W0'][:, 35:42] *= s
    return Wd
def phase_masks(D):
    ph = D['phases']  # [E,500,6]
    return ph
tr_ph = tr['phases']; tg_ph = tg['phases']
dz_tg = tg['obs'][:,:,51]-tg['obs'][:,:,9]; dxy_tg = np.linalg.norm(tg['obs'][:,:,49:51]-tg['obs'][:,:,7:9],axis=-1)
gq_tr = tr['obs'][:,:,60]; gq_tg = tg['obs'][:,:,60]
def before_grasp(D):
    m = np.zeros(D['obs'].shape[:2], bool)
    for e in range(m.shape[0]):
        g = D['phase_first_step'][e,1]; g = 500 if g<0 else g
        m[e,:g] = True
    return m
bg_tr = before_grasp(tr); bg_tg = before_grasp(tg)
band_tr = bg_tr & (dz_tr>0.06)&(dz_tr<0.13)&(dxy_tr<0.03)
band_tg = bg_tg & (dz_tg>0.06)&(dz_tg<0.13)&(dxy_tg<0.03)&(gq_tg>0.036)
hold_tr = tr_ph[:,:,1] & tr_ph[:,:,2] & ~tr_ph[:,:,4]   # grasped & lifted, not yet placed
post_tr = tr_ph[:,:,5]
def release_step(a7, D, e):
    c = D['phase_first_step'][e,3]
    if c<0: return -1
    idx = np.where(a7[c:]<0)[0]
    return c+idx[0] if len(idx) else -1
rel_o = np.array([release_step(a_tr_o[e,:,7], tr, e) for e in range(100)])
com_o = np.array([commit_step(a_tr_o[e,:,7]) for e in range(100)])
print('train band states', band_tr.sum(), 'target clean band states', band_tg.sum())
print(f"{'s':>5} | trainDuty targDuty | commit shift med/p90 | commit dz med | hold open% | postrel flips% | rel delay med/max | mean|da| tr tg")
for s in [1.0,1.2,1.389,1.6,2.0,2.5]:
    Ws = make_W(s); A_tr = acts(Ws, tr['obs']); A_tg = acts(Ws, tg['obs'])
    duty_tr = (A_tr[:,:,7][band_tr]>0).mean(); duty_tg = (A_tg[:,:,7][band_tg]>0).mean()
    com = np.array([commit_step(A_tr[e,:,7]) for e in range(100)])
    ok = (com>=0)&(com_o>=0); shift = com[ok]-com_o[ok]
    cdz = np.array([geom(tr['obs'][e],com[e])[1] for e in range(100) if com[e]>=0])
    hold_open = (A_tr[:,:,7][hold_tr]<0).mean()*100
    pr = A_tr[:,:,7][post_tr]; po = a_tr_o[:,:,7][post_tr]; flips = (np.sign(pr)!=np.sign(po)).mean()*100
    rel = np.array([release_step(A_tr[e,:,7], tr, e) for e in range(100)]); okr=(rel>=0)&(rel_o>=0); rd = rel[okr]-rel_o[okr]
    da_tr = np.abs(A_tr[:,:,:7]-a_tr_o[:,:,:7]).mean(); da_tg = np.abs(A_tg[:,:,:7]-a_tg_o[:,:,:7]).mean()
    print(f"{s:5.2f} | {duty_tr:.2f}      {duty_tg:.2f}     | {np.median(shift):+.0f}/{np.percentile(shift,90):+.0f}  (n never={np.sum(com<0)}) | {np.median(cdz):.3f} | {hold_open:.1f} | {flips:.1f} | {np.median(rd):+.0f}/{rd.max():+.0f} | {da_tr:.3f} {da_tg:.3f}")
```