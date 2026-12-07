HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy under-reaches towards the cube laterally (its lateral aim is pulled towards a preferred hand position) and forward, so far-side cubes are met with a finger on or beside them and near cubes are pinched behind the grip site; the heavy cube turns these into jams, stalls and pivot-out drops, and held cubes also sag under the extra load.

The stiffness probes correct my earlier worry: measured directly, the lateral restoring slope with the cube in the hand is -0.243 per mm originally and -0.228 with the selective gain correction at 1.2 (steady hold -0.298 and -0.246), so the held position stays stable, and the drive at the recorded grasp position of far-side cubes still points to the preferred position (-1.5 against -4.4 mm per step). The selective correction at 1.2 moves the far-side approach equilibrium by +4.2 mm and the near side by +0.2 mm, as the calibration law predicts. Weakening the gripper-y reading is less effective (+2.2 mm at half strength), and a uniform shift moves both sides equally and displaces the steady hold by 8.6 mm. So the selective gain correction is the best lateral candidate. The open issue is its effect on the non-lateral outputs in closed loop, where the real lateral error will be smaller than recorded. I will emulate that: for approach and closing states, move the gripper sideways until the edited policy's lateral drive equals the original drive at the recorded state, then compare the edited policy's dive and gripper commands at the displaced state with the original commands at the recorded state. The edit passes if those commands match closely, in particular the gripper closing trigger.

```python
def consistent_states(Wn, S, iters=4):
    """for each state find lateral gripper displacement d so that edited lateral drive(S shifted by d) = original lateral drive(S)"""
    a0_ = np.clip(act_raw(W, S), -1, 1)[:, :7]
    Jrows = np.array([jac(s[10:17])[1] for s in S])
    target = (a0_ * ss_gain * Jrows).sum(axis=1) * 1000
    def drive(Sx):
        a = np.clip(act_raw(Wn, Sx), -1, 1)[:, :7]
        return (a * ss_gain * Jrows).sum(axis=1) * 1000
    d = np.zeros(len(S)); f0 = drive(S) - target
    d1 = np.full(len(S), 0.002); 
    Sx = np.concatenate([shift_eef_lateral(S[i:i+1], d1[i]) for i in range(len(S))]); f1 = drive(Sx) - target
    for _ in range(iters):
        denom = np.where(np.abs(f1 - f0) < 1e-9, 1e-9, f1 - f0)
        d2 = d1 - f1 * (d1 - d) / denom
        d2 = np.clip(d2, -0.01, 0.03)
        d, f0 = d1, f1
        d1 = d2
        Sx = np.concatenate([shift_eef_lateral(S[i:i+1], d1[i]) for i in range(len(S))]); f1 = drive(Sx) - target
    return Sx, d1, f1

# late-approach and closing states from training episodes (steps closing-25 .. closing+2), subsampled
rs = np.random.RandomState(7)
late_states = []; late_meta = []
for e in range(100):
    for t in range(int(tc[e]) - 25, int(tc[e]) + 3, 3):
        late_states.append(To[e, t]); late_meta.append((e, t - int(tc[e])))
late_states = np.array(late_states); late_meta = np.array(late_meta)
pick = rs.choice(len(late_states), 260, replace=False)
LS = late_states[pick]; LM = late_meta[pick]
ao = np.clip(act_raw(W, LS), -1, 1)
print('late-approach/closing states: n', len(LS), '; cube y mean %.1f sd %.1f mm' % (LS[:, 1].mean()*1000, LS[:, 1].std()*1000))
for g_eff in [1.2, 1.3]:
    Wn = selective_y_edit(W, sets['C'], 1 + (g_eff - 1) / fC)
    Sx, dd, resid = consistent_states(Wn, LS)
    an = np.clip(act_raw(Wn, Sx), -1, 1)
    an_open = np.clip(act_raw(Wn, LS), -1, 1)
    pred = 0.615 * (g_eff - 1) * (LS[:, 1] + 0.0145)
    farm_ = LS[:, 1] > 0.015
    print(f'\nselective C, effective gain {g_eff}: lateral displacement found: corr with calibration-law prediction {np.corrcoef(dd, pred)[0,1]:.3f}, slope {np.polyfit(pred, dd, 1)[0]:.2f}; residual drive mismatch mean |.| {np.abs(resid).mean():.3f} mm/step')
    for j, nm in [(1, 'a1'), (3, 'a3'), (5, 'a5'), (7, 'a7')]:
        print(f'   {nm}: mean |edited(displaced) - orig(recorded)| all {np.abs(an[:, j]-ao[:, j]).mean():.4f}, far-side {np.abs(an[farm_, j]-ao[farm_, j]).mean():.4f}; mean signed far-side {np.mean(an[farm_, j]-ao[farm_, j]):+.4f} | open-loop (same recorded states) far-side signed {np.mean(an_open[farm_, j]-ao[farm_, j]):+.4f}')
    flips = (np.sign(an[:, 7]) != np.sign(ao[:, 7]))
    print(f'   a7 sign differs in {flips.mean():.3f} of states (far-side {flips[farm_].mean():.3f}); among differing: edited positive in {(an[flips, 7] > 0).mean() if flips.any() else float("nan"):.2f}')
    near_close = (LM[:, 1] >= -6)
    print(f'   states within 6 steps of closing: a7 orig mean {ao[near_close, 7].mean():+.3f}, edited {an[near_close, 7].mean():+.3f}; far-side only orig {ao[near_close & farm_, 7].mean():+.3f} edited {an[near_close & farm_, 7].mean():+.3f}')
```