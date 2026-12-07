HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (its tip ends about 20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its hand at the handle site, never gets a finger behind the lever, only presses the tip, slips off at 0.75-1.08 rad and the latch never releases.

Run 97 confirms at the network level that V10 improves the turn. The along-lever attractor moves from -34.6 to -38.2 mm at mid-turn and from -38.8 to -44.1 mm in the late turn, and the gripper mismatch at the ideal state drops from 0.35-0.46 to 0.07-0.12. The early turn changes little (-34.7 to -35.6 mm) and the approach is the same for both (about -42 mm).

Two results need a closer look before I trust either variant in the later phases. In the pull the attractor sits at about -62 mm for both variants, with a weak restoring slope (-0.18 per mm). In the hold the slope is essentially zero (-0.03), so the attractor there is not meaningful. A weak slope means a small command mismatch produces a large apparent attractor shift, so the -62 mm may reflect a mismatch of only about 3 mm per step rather than a real 17 mm error. But in the pull the hand is pressing the lever against its stop while dragging the door, so a systematic mismatch along the lever is a change in pressing force, which matters just before and during the door release.

This run therefore looks at the commands themselves: for the release, early pull, late pull and hold, the original policy's commanded hand velocity at the habitual state (along the lever, along the door normal, and the third axis) against the edited policy's command at the exactly displaced state, plus their difference. If the mismatch is small compared with the command itself and does not reverse the pressing or pulling direction, the pull phase is fine; if the edited policy presses or pulls markedly less, I need to correct the pull phase.

```python
def cmd3(W_, O_, l_, n_, u_):
    a_ = np.clip(raw_out(W_, O_), -1, 1)
    J = jac6(O_[:, 14:21])[0][:, :3, :]
    v = np.einsum('nij,nj->ni', J, 0.05 * a_[:, :7]) * 1e3
    return np.c_[(v * l_).sum(1), (v * n_).sum(1), (v * u_).sum(1)], a_

# check sign of my door-normal axis: positive nB should point from the robot side toward the door (handle sticks out along -normal)
i0 = succ_tr[0]; Rw0 = handle_frames(TR, i0)[0]
print('nB vs handle-frame y axis (dot):', float(nB[0] @ Rw0[:, 1]), '| uB vs handle-frame z axis:', float(uB[0] @ Rw0[:, 2]))

sets2 = {'approach near': (dB < 0.06) & (np.abs(qB) < 0.1) & (hB < 0.05) & (tB < 90), 'turn q 0.5-0.9': (qB >= 0.5) & (qB < 0.9) & (hB < 0.05),
         'late turn q 0.9-1.13': (qB >= 0.9) & (qB < 1.13) & (hB < 0.05), 'release q>1.13,h<0.05': (qB >= 1.13) & (hB < 0.05),
         'early pull h .05-.15': (hB >= 0.05) & (hB < 0.15), 'late pull h .15-.3': (hB >= 0.15) & (hB < 0.3), 'hold h>.3 (first 40 steps)': None, 'hold h>.3 (rest)': None}
# hold split: first 40 steps after reaching 0.3
hold_idx = np.zeros(len(OB), bool); hold_late = np.zeros(len(OB), bool)
for k in range(len(succ_tr)):
    hk_ = hB[k * 500:(k + 1) * 500]; t3 = np.argmax(hk_ >= 0.3)
    hold_idx[k * 500 + t3:k * 500 + min(t3 + 40, 500)] = True; hold_late[k * 500 + min(t3 + 40, 500):(k + 1) * 500] = True
sets2['hold h>.3 (first 40 steps)'] = hold_idx & (hB >= 0.3); sets2['hold h>.3 (rest)'] = hold_late & (hB >= 0.3)
rng = np.random.default_rng(2)
rows = []
for sn, mk in sets2.items():
    ii = np.where(mk)[0]
    if len(ii) > 600: ii = rng.choice(ii, 600, replace=False)
    O_ = OB[ii]; l_ = lB[ii]; n_ = nB[ii]; u_ = uB[ii]
    ref, aref = cmd3(Worig, O_, l_, n_, u_)
    Od = cf_obs(O_, -0.045 * l_)
    r = dict(phase=sn, n=len(ii), ref_al=ref[:, 0].mean(), ref_n=ref[:, 1].mean(), ref_u=ref[:, 2].mean(), ref_speed=np.linalg.norm(ref, axis=1).mean(), ref_sat=(np.abs(aref[:, :7]) >= 1).mean())
    for nm, Wd in (('V4', W_V4), ('V10', W_V10)):
        c_, a_ = cmd3(Wd, Od, l_, n_, u_)
        dd = c_ - ref
        r[nm + ' d_al'] = dd[:, 0].mean(); r[nm + ' d_n'] = dd[:, 1].mean(); r[nm + ' d_u'] = dd[:, 2].mean(); r[nm + ' |d|'] = np.linalg.norm(dd, axis=1).mean()
    rows.append(r)
print(pd.DataFrame(rows).round(2).to_string())
```