HYPOTHESIS: The target environment's cube sensor reads the cube position with a constant +1.0 cm bias in x plus 3 mm white noise per axis; the bias makes the policy stop its gripper about 1 cm too far in +x so that a fifth of grasps land on the edge of the finger pads and slip after lifting, while the noise only adds a zero-mean command perturbation smaller than the policy's own dither.

The forward passes separate the two effects cleanly. The bias produces a systematic action shift in every phase (for example +0.07 on joints 3 and 6 and −0.05 to −0.09 on the gripper), with root-mean-square change about equal to the mean shift, so it acts as a consistent push. The noise produces no mean shift at all (under 0.003 everywhere) and a spread of 0.04 to 0.25, against a natural step-to-step change of 0.6 to 1.3 while holding, and it flips the gripper sign on only 2% of steps. No normalised input is near the clip of 10, so the first layer is exactly linear in the cube reading and a correction through b0 can cancel the bias exactly. Before building that, I want two more facts: whether matched episodes show the expected shift of about −1 cm in true grasp offset and how lift timing compares, and a causal check that the cube-x reading drives the gripper's commanded x motion. For the latter I will fit a simple data model of end-effector displacement from joint displacement near the cube, then sweep an offset on the x reading over several strengths and see how the commanded x motion responds. A monotonic response that crosses zero at a displaced position would confirm the pathway and show what a correction must undo.

```python
ot, og = tr['obs'], tg['obs']
# ---- matched-episode comparison of true grasp offset and lift timing ----
cmp = pd.DataFrame(dict(ep=np.arange(20), fl_tr=st.first_lift[:20].values, fl_tg=sg.first_lift.values,
                        gx_tr=st.gx_at_lift[:20].values, gx_tg=sg.gx_at_lift.values))
cmp['dgx'] = cmp.gx_tg - cmp.gx_tr
print(cmp.round(4).to_string(index=False))
dd = cmp.dgx.dropna()
print('matched difference in true g2c_x at lift (target - train): mean %.4f  sd %.4f  se %.4f' % (dd.mean(), dd.std(), dd.std() / np.sqrt(len(dd))))
print('first lift step: train(100) median %d, 90th pct %d, >150: %d/100 | target median %d, >150: %d/20' % (
    np.median(st.first_lift), np.percentile(st.first_lift, 90), (st.first_lift > 150).sum(), np.median(sg.first_lift), (sg.first_lift > 150).sum()))

# true offset just BEFORE the grip closes: steps where gripper is within 2.5 cm vertically and fingers still open
def pregrasp_gx(o, lifted, bias):
    out = []
    for i in range(o.shape[0]):
        L = lifted[i].astype(bool); fl = int(np.argmax(L)) if L.any() else 500
        gap = o[i, :, 56] - o[i, :, 57]
        m = (np.arange(500) < fl) & (np.abs(o[i, :, 9]) < 0.02) & (gap > 0.06)
        out.append((o[i, m, 7] - bias).mean() if m.sum() >= 3 else np.nan)
    return np.array(out)
pt, pg = pregrasp_gx(ot, tr['is_success'], 0.0), pregrasp_gx(og, tg['is_success'], 0.010)
print('true g2c_x while aligned in z with fingers open: train(100) mean %.4f sd %.4f | train[0:20] mean %.4f | target mean %.4f sd %.4f' % (
    np.nanmean(pt), np.nanstd(pt), np.nanmean(pt[:20]), np.nanmean(pg), np.nanstd(pg)))

# ---- data model: end-effector displacement from joint displacement, near the cube (training data) ----
d = np.linalg.norm(ot[..., 7:10], axis=2)
near = (d[:, :-1] < 0.10)
dq = (ot[:, 1:, 10:17] - ot[:, :-1, 10:17])[near]
de = (ot[:, 1:, 45:48] - ot[:, :-1, 45:48])[near]
Jfit, *_ = np.linalg.lstsq(dq, de, rcond=None)          # (7,3): de ~ dq @ Jfit
pred = dq @ Jfit
print('\nlocal kinematic model (data fit, n=%d): R2 per axis x %.3f y %.3f z %.3f' % (
    len(dq), *[1 - ((de[:, k] - pred[:, k]) ** 2).sum() / ((de[:, k] - de[:, k].mean()) ** 2).sum() for k in range(3)]))
print('Jfit^T (rows = eef x,y,z ; cols = joints 0..6):'); print(Jfit.T.round(3))

# ---- causal sweep: shift the x reading (cube_pos x and g2c x together) and look at commanded eef motion ----
W = {n: load_original(n) for n in NAMES}
lifted = tr['is_success'].astype(bool)
sel = ((d < 0.06) & ~lifted)                  # close to the cube, before lifting (alignment / grasp phase)
Osel = ot[sel]
print('\nsweep on %d training observations with |g2c|<6 cm before lift:' % len(Osel))
print(' shift_x[mm]  cmd eef dx  cmd eef dy  cmd eef dz  [mm per step, = 0.05*a @ Jfit]   mean a7')
for s in [-20, -10, -5, 0, 5, 10, 20]:
    O2 = Osel.copy(); O2[:, 0] += s * 1e-3; O2[:, 7] += s * 1e-3
    a = policy_act(W, O2)
    v = (0.05 * a[:, :7]) @ Jfit * 1e3
    print('   %+5d      %+7.3f     %+7.3f     %+7.3f                                   %+.3f' % (s, v[:, 0].mean(), v[:, 1].mean(), v[:, 2].mean(), a[:, 7].mean()))

# same sweep but shifting only one of the two input columns, to see which pathway carries the effect
print('\npathway split at +10 mm: commanded eef dx change relative to no shift [mm/step]')
a0 = policy_act(W, Osel); v0 = ((0.05 * a0[:, :7]) @ Jfit * 1e3)[:, 0].mean()
for name, cols in [('cube_pos x only', [0]), ('g2c x only', [7]), ('both', [0, 7])]:
    O2 = Osel.copy(); O2[:, cols] += 0.010
    v = ((0.05 * policy_act(W, O2)[:, :7]) @ Jfit * 1e3)[:, 0].mean()
    print('  %-16s %+.3f' % (name, v - v0))
```