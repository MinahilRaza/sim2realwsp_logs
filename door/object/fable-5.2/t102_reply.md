HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 101 only wrote the notes; the file now holds the V10 definition, the comparison numbers and the open points.

Three robustness checks remain for the saved edit. First, which inputs it actually touches: I expect the change in W0 to be confined to the eight columns for door position, handle position, hinge angle and handle angle. That matters because it would mean the arm's own feedback path (joint angles, velocities, hand pose to action) is untouched, so the edit cannot destabilise the arm loop; it only changes where the policy believes the handle is. Second, the hook-depth prediction by handle angle redone for V10, at tip positions -18, -20 and -22 mm; it should now be close to training's distribution through the whole turn. Third, the spread across the 100 training start states of the realised shift per episode, split by door yaw, to confirm the fix does not depend on a particular door placement.

If the changed columns are as expected, the overlap is training-like, and the per-episode spread is a few millimetres with no yaw trend, the edit is robust in the sense the task asks for.

```python
# (a) which inputs does the edit touch?
dW = load('W0') - load_original('W0'); db = load('b0') - load_original('b0')
colnorm = np.linalg.norm(dW, axis=0)
changed = np.where(colnorm > 1e-12)[0]
print('changed W0 columns:', [(int(c), names[int(c)], round(float(colnorm[c]), 2)) for c in changed])
print('rank of dW0 (singular values > 1e-9):', int((np.linalg.svd(dW, compute_uv=False) > 1e-9).sum()), '| |db0| norm %.2f' % np.linalg.norm(db),
      '| relative size: |dW0|_F/|W0|_F = %.2f' % (np.linalg.norm(dW) / np.linalg.norm(load_original('W0'))))
print('W1,b1,W2,b2 untouched:', edited())

# (b) hook depth by handle angle with V10 shifts
dp10_loc = np.zeros_like(dp10)
for k, i in enumerate(succ_tr):
    Rw_ = handle_frames(TR, i)
    dp10_loc[k * 500:(k + 1) * 500] = np.einsum('tji,tj->ti', Rw_, dp10[k * 500:(k + 1) * 500])
ep_pos = {int(i): k for k, i in enumerate(succ_tr)}
shift10 = lambda i: dp10_loc[ep_pos[int(i)] * 500:(ep_pos[int(i)] + 1) * 500]
summ(per_bin(TR, succ_tr, zero, 25.0), 'TRAIN recorded (tip +25 mm)')
for tip in (-20.0, -18.0, -22.0):
    summ(per_bin(TR, succ_tr, shift10, tip), 'PREDICTED target with V10, tip %+.0f mm' % tip)

# (c) per-episode realised shift, by door yaw tercile
ep_rows = []
for k, i in enumerate(succ_tr):
    sl_ = slice(k * 500, (k + 1) * 500)
    q_ = qB[sl_]; h_ = hB[sl_]; d_ = dB[sl_]; t_ = tB[sl_]; loc = dp10_loc[sl_] * 1e3
    o0 = TR['obs'][i][0]
    r = dict(ep=int(i), yaw=np.arctan2(o0[4] - o0[1], o0[3] - o0[0]), door_x=o0[0], door_y=o0[1])
    for pn, mk in (('appr', (d_ < 0.06) & (np.abs(q_) < 0.1) & (h_ < 0.05) & (t_ < 90)), ('turn', (q_ >= 0.1) & (q_ < 1.13) & (h_ < 0.05)), ('pull', (h_ >= 0.05) & (h_ < 0.3))):
        if mk.sum():
            r[pn + '_al'] = loc[mk, 0].mean(); r[pn + '_n'] = loc[mk, 1].mean(); r[pn + '_u'] = loc[mk, 2].mean()
    ep_rows.append(r)
E_ = pd.DataFrame(ep_rows)
yy = np.unwrap(E_.yaw.values); E_['yaw_rel'] = yy - np.median(yy)
E_['yaw_tercile'] = pd.qcut(E_.yaw_rel, 3, labels=['low', 'mid', 'high'])
print('per-episode realised shift (mm), V10: overall mean / sd / min / max')
print(E_[[c for c in E_.columns if c.endswith(('_al', '_n', '_u'))]].agg(['mean', 'std', 'min', 'max']).round(1).to_string())
print(E_.groupby('yaw_tercile', observed=True)[['yaw_rel', 'appr_al', 'appr_n', 'appr_u', 'turn_al', 'turn_n', 'turn_u', 'pull_al', 'pull_n']].mean().round(2).to_string())
print('yaw range (rad): %.3f .. %.3f' % (E_.yaw_rel.min(), E_.yaw_rel.max()))
```