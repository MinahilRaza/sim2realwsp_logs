HYPOTHESIS: the cube is roughly three times heavier in the target environment; the policy under-reaches towards the cube laterally (its lateral aim is pulled towards a preferred hand position) and forward, so far-side cubes are met with a finger on or beside them and near cubes are pinched behind the grip site; the heavy cube turns these into jams, stalls and pivot-out drops, and held cubes also sag under the extra load.

The closed-loop emulation supports the selective lateral correction: when the gripper is displaced to where the edited policy has the same lateral drive as the original (displacements match the calibration law, correlation 0.98), the gripper command is essentially unchanged (far-side change +0.01 at gain 1.2 against +0.16 if evaluated open-loop on the recorded states; sign differs in under 3% of states) and a1 and a3 change by 0.01-0.02. The only notable side effect is on the wrist command a5 for far-side cubes (+0.10 at gain 1.2, +0.15 at 1.3). Before fixing the lateral design I want to know whether the forward direction can be treated the same way, since off-centre pinches in x cause the drops. The critical question there is what the policy does with a wrong g2c x reading once the cube is held: if the forward drive and the lift respond strongly to g2c x in the hand, an x correction is unsafe. I will probe pre-lift and hold states with shifted g2c x and cube x readings (lift command, gripper command, forward and vertical drive) and run the per-unit path analysis for the g2c x reading, forward placement against lift and gripper effects.

```python
Jx_hold = np.mean([jac(s[10:17])[0] for s in HT[:40]], axis=0); Jz_hold = np.mean([jac(s[10:17])[2] for s in HT[:40]], axis=0)
def xz_drive(Wd, S):
    a = np.clip(act_raw(Wd, S), -1, 1)
    return ((a[:, :7] * ss_gain * Jx_hold).sum(axis=1) * 1000).mean(), ((a[:, :7] * ss_gain * Jz_hold).sum(axis=1) * 1000).mean(), a.mean(axis=0)

print('effect of a shifted forward reading (cube x and g2c x together, as for a displaced cube) on recorded states')
print(' states           | shift mm | d forward drive mm/step | d vertical drive mm/step | d a1     d a3     d a5     d a7   | frac a7>0')
for nm, S in [('pre-lift', PL), ('early hold', EH[::6]), ('steady hold', HT[:600])]:
    vx0, vz0, a0m = xz_drive(W, S)
    for dx in [-0.012, -0.006, 0.006, 0.012]:
        V = shift_cube(S, dx=dx)
        vx, vz, am = xz_drive(W, V)
        print(f' {nm:16s} | {dx*1000:+5.1f} | {vx-vx0:+.3f} | {vz-vz0:+.3f} | {am[1]-a0m[1]:+.4f} {am[3]-a0m[3]:+.4f} {am[5]-a0m[5]:+.4f} {am[7]-a0m[7]:+.4f} | {(np.clip(act_raw(W, V), -1, 1)[:, 7] > 0).mean():.3f}')

# forward stiffness in the hold: rigid displacement of hand+cube along x
print('\nsteady hold, rigid displacement of hand and cube along x: forward and vertical drive (mm/step)')
for dx in [-0.02, -0.01, 0.0, 0.01, 0.02]:
    S = shift_xz(HT[:200], dx, 0.0)
    vx, vz, _ = xz_drive(W, S)
    print(f'  dx {dx*1000:+5.1f} mm: forward drive {vx:+.3f}, vertical drive {vz:+.3f}')

# per-unit path analysis for the g2c x reading: forward placement in the approach vs lift at pre-lift
Jx_app = Jx; fwd_w = Jx_app * ss_gain * 1000
late_app = SA[SA[:, 9] > -0.07]
effAx, fullAx = unit_patch_effects(late_app[:300], [7], [0.006])
fwdA = effAx[:, :7] @ fwd_w
effGx, fullGx = unit_patch_effects(PL, [7], [0.010])
print('\nlate approach: g2c x +6 mm -> forward drive %+.3f mm/step (sum of unit effects %+.3f), a7 %+.4f' % (fullAx[:7] @ fwd_w, fwdA.sum(), fullAx[7]))
print('pre-lift: g2c x +10 mm -> a1 %+.4f a3 %+.4f a5 %+.4f a7 %+.4f' % (fullGx[1], fullGx[3], fullGx[5], fullGx[7]))
fwd_share = fwdA / fwdA.sum(); liftx_share = effGx[:, 1] / (np.abs(effGx[:, 1]).sum() + 1e-12)
print('correlation between unit forward effect and unit lift effect: %.3f ; top-20 forward units carry %.2f of forward effect and %.2f of sum|lift effect|' % (np.corrcoef(fwdA, effGx[:, 1])[0, 1], np.sort(np.abs(fwd_share))[::-1][:20].sum(), np.abs(liftx_share[np.argsort(-np.abs(fwd_share))[:20]]).sum()))
```