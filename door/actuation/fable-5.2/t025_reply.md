HYPOTHESIS: All 8 action channels are applied 2 steps late and the arm joints track with kp about 30 instead of 50; with only 60% of the training force on the unsaturated load-carrying joints, the gripper slides along the handle instead of pushing it, the posture reaches the end of the policy's stiff posture schedule while the handle is still near 1.09 rad, and it then sits in a static, friction-locked stall; the delay additionally leaves the wrist feedback loops (joints 4 and 6) marginal.

The stall test changed my picture of the end state. The handle there is locked, not softly balanced: its angle varies by 0.0001 or less in two episodes and by about 0.001 in the others over 220 steps, despite command fluctuations of 0.06-0.17 on joints 0, 1 and 5, and the fitted sensitivity is zero. Combined with the policy's stiff posture feedback (about -10 per rad on joint 0), this means extra gain applied at the stall would move the posture set point by only about 0.02 rad, so I should not expect the edit to rescue an episode after it has stalled. The benefit has to come earlier, in the turn: a loaded joint moves at (stiffness × command − load) / damping, so for a command of 0.7 against a load of 0.9 the loaded-direction speed rises from 0.013 to 0.073 rad/s with the 50/30 scale while unloaded directions speed up only 1.67 times, which turns the motion back towards pushing the handle instead of sliding along it. The late-turn regression is confounded by the approach to the stall, so I will not use it. Next I will test a targeted delay accommodation: reducing only the reading of the two wrist velocities (joints 4 and 6), whose loops dominate the marginal mode, and compare it with the global velocity scale on both the loop model and the side effect on mean commands in recorded states.

```python
def make_edit3(rows_scale, vel_scale=None, tau=0.0):
    # rows_scale: {row: factor} on W2/b2 ; vel_scale: {joint: gamma} on the joint_vel reading (about zero velocity)
    Wd = {n: load_original(n).copy() for n in NAMES}
    W0o = load_original('W0')
    if vel_scale:
        for j, g in vel_scale.items():
            direct = W0o[:, VEL[j]]
            Wd['W0'][:, VEL[j]] += (g - 1.0) * direct
            Wd['b0'] += (g - 1.0) * direct * muv[VEL[j]] / sig[VEL[j]]
    for r, sc in rows_scale.items():
        Wd['W2'][r] *= sc; Wd['b2'][r] *= sc
    return Wd

variants = [('original', make_edit3({})),
            ('P1: rows 0,1,2,3,5 x5/3', make_edit3(LOADED)),
            ('P1 + wrist vel (j4,j6) x0.6', make_edit3(LOADED, {4: 0.6, 6: 0.6})),
            ('P1 + wrist vel (j4,j6) x0.48', make_edit3(LOADED, {4: 0.48, 6: 0.48})),
            ('P1 + all vel x0.6', make_edit3(LOADED, {j: 0.6 for j in range(7)})),
            ('wrist vel (j4,j6) x0.6 only', make_edit3({}, {4: 0.6, 6: 0.6}))]
print('TARGET plant, delay 2 (linearised free-arm loop)')
for name, Wd in variants:
    print(f'{name:30s} approach:', mode_table(Wd, S_app_tg, PL_TG, 2))
    print(f'{"":30s} turn    :', mode_table(Wd, S_turn_tg, PL_TG, 2))

# side effects of the velocity-reading change alone on the commands (pre-clip), recorded states by phase
def phase_sets():
    out = {}
    for nm, D, n in (('train', tr, 100), ('target', tg, 20)):
        O = D['obs'][:n]; d = np.linalg.norm(O[..., 10:13], axis=-1); h = np.abs(O[..., 13]); hg = O[..., 6]
        out[nm + ' reach'] = O[(h < 0.03) & (d > 0.02)]
        out[nm + ' turn'] = O[(h > 0.3) & (h < 1.0) & (hg < 0.1)]
        out[nm + ' pull'] = O[(hg > 0.1) & (hg < 0.3)]
        out[nm + ' hold'] = O[hg > 0.3]
    return out
PH = phase_sets()
print('\nShift of the mean pre-clip arm command caused by the velocity-reading change alone (edited minus original), a0..a6')
for name, vs in (('wrist vel (j4,j6) x0.6', {4: 0.6, 6: 0.6}), ('all vel x0.6', {j: 0.6 for j in range(7)})):
    Wd = make_edit3({}, vs)
    for ph, O in PH.items():
        d = policy_forward(Wd, O)[-1][:, :7] - policy_forward(W, O)[-1][:, :7]
        print(f'  {name:24s} {ph:13s} n={len(O):5d} mean shift {d.mean(0).round(2)}  rms {np.sqrt((d ** 2).mean(0)).round(2)}')
```