HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy under-reaches towards the cube laterally and forward by a fixed fraction, so far-side cubes are met with a finger on or beside them and near cubes are pinched behind the grip site; the light cube forgives this, the heavy cube jams, stalls or pivots out, and held cubes sag under the extra load.

The probe confirms that expanding the cube-position reading about the preferred point moves the lateral equilibrium exactly as the calibration law predicts: for far-side cubes the gripper equilibrium shifts towards the cube by 4.5, 6.7, 8.9 and 13.2 mm for expansion factors 1.2, 1.3, 1.4 and 1.6 (predicted 4.4, 6.6, 8.8, 13.2), while near-side cubes move by less than 2 mm. The remap is exactly equivalent to feeding shifted observations (difference 1e-15) and stays far from the input clip. So the approach side of the edit is understood. What remains is the side effect once the cube is in the hand, where the reading stays offset by (factor - 1) x (cube position - preferred point) even though the cube is centred. I will now run the remapped weights on recorded grasp-phase states (from the start of closing to lift-off) and on recorded hold states, split by cube position, and compare lift commands, the timing of the lift onset and the gripper command sign with the original policy. The edit is acceptable only if the lift onset is not delayed or weakened, the gripper stays closed, and the hold-phase lift drive changes by no more than a few hundredths of an action unit.

```python
def grasp_phase_compare(Wn, O, A, tcs, attempts, label):
    """open-loop comparison on recorded states from closing start to 12 steps after first lift-off"""
    first = attempts.groupby('ep').first()
    rows = []
    for e in first.index:
        t0, t1 = int(tcs[e]), int(min(first.t[e] + 12, 499))
        if t0 < 0 or t1 <= t0: continue
        S = O[e, t0:t1]
        ao = np.clip(act_raw(W, S), -1, 1); an = np.clip(act_raw(Wn, S), -1, 1)
        # lift onset: first step where a1 < -0.5
        lo = np.argmax(ao[:, 1] < -0.5) if (ao[:, 1] < -0.5).any() else 99
        ln = np.argmax(an[:, 1] < -0.5) if (an[:, 1] < -0.5).any() else 99
        rows.append(dict(ep=e, cy=O[e, 0, 1] * 1000, cx=O[e, 0, 0] * 1000, onset_o=lo, onset_n=ln,
                         a1_o=ao[:, 1].mean(), a1_n=an[:, 1].mean(), a7flip=(np.sign(ao[:, 7]) != np.sign(an[:, 7])).mean(),
                         a7pos_o=(ao[:, 7] > 0).mean(), a7pos_n=(an[:, 7] > 0).mean(),
                         lift_o=ao[-12:, 1].mean(), lift_n=an[-12:, 1].mean(), d_lat=np.abs(an[:, [0, 2]] - ao[:, [0, 2]]).mean()))
    d = pd.DataFrame(rows)
    print(f' {label}: n={len(d)} | lift onset step (rel. to closing start) orig {d.onset_o.mean():.2f} edit {d.onset_n.mean():.2f}, onset later by >=2 steps in {(d.onset_n - d.onset_o >= 2).sum()} eps, never in {(d.onset_n == 99).sum()} (orig {(d.onset_o == 99).sum()})'
          f' | mean a1 during 12 steps after lift-off orig {d.lift_o.mean():+.3f} edit {d.lift_n.mean():+.3f} | frac a7>0 orig {d.a7pos_o.mean():.3f} edit {d.a7pos_n.mean():.3f} | a7 sign flips {d.a7flip.mean():.3f}')
    return d

def hold_compare(Wn, S, label):
    ao = np.clip(act_raw(W, S), -1, 1); an = np.clip(act_raw(Wn, S), -1, 1)
    d = (an - ao).mean(axis=0)
    print(f' {label}: n={len(S)} | change in mean a1 {d[1]:+.4f} a3 {d[3]:+.4f} a5 {d[5]:+.4f} | a0 {d[0]:+.4f} a2 {d[2]:+.4f} a4 {d[4]:+.4f} a6 {d[6]:+.4f} | frac a7>0 orig {(ao[:,7]>0).mean():.3f} edit {(an[:,7]>0).mean():.3f}')
    return d

# hold states split by where the held cube currently is
HT = sample_held(To, 3000, 5)
print('held states (train): cube y mean %.1f sd %.1f mm, cube x mean %.1f sd %.1f mm' % (HT[:, 1].mean()*1000, HT[:, 1].std()*1000, HT[:, 0].mean()*1000, HT[:, 0].std()*1000))
# early hold states: just after lifting (steps lift-off+5 .. +40), where the cube is still near its original position
def early_hold(O, attempts, lo=5, hi=40):
    first = attempts.groupby('ep').first(); S = []
    for e in first.index:
        t = int(first.t[e])
        seg = O[e, t + lo:min(t + hi, 499)]
        S.append(seg[seg[:, 2] > 0.84])
    return np.concatenate(S)
EH = early_hold(To, aT)
print('early hold states: n %d cube y mean %.1f sd %.1f, range %.1f..%.1f mm' % (len(EH), EH[:, 1].mean()*1000, EH[:, 1].std()*1000, EH[:, 1].min()*1000, EH[:, 1].max()*1000))

for gy_ in [1.2, 1.3, 1.4, 1.6]:
    print(f'\n=== lateral expansion g_y = {gy_} ===')
    Wn = remap_weights(W, *cube_remap(gy=gy_))
    d = grasp_phase_compare(Wn, To, Ta, tc, aT, 'grasp phase, all train eps')
    far_eps = d[d.cy > 15]; 
    print(f'   far-side cubes (cube y > 15 mm, n={len(far_eps)}): onset orig {far_eps.onset_o.mean():.2f} edit {far_eps.onset_n.mean():.2f}; a1 after lift-off orig {far_eps.lift_o.mean():+.3f} edit {far_eps.lift_n.mean():+.3f}; frac a7>0 orig {far_eps.a7pos_o.mean():.3f} edit {far_eps.a7pos_n.mean():.3f}')
    hold_compare(Wn, EH[EH[:, 1] > 0.010], 'early hold, cube y > +10 mm')
    hold_compare(Wn, EH[EH[:, 1] < -0.010], 'early hold, cube y < -10 mm')
    hold_compare(Wn, HT, 'steady hold (all)')
```