HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold; a residual weak bin (robot1, yaw ≥ 40°) comes from the wider body under its outer finger.

The alternatives now have numbers for both environments. Uniform shoulder scaling on top of B (`ALT`, ×0.5 and ×0.3) gives only 0.15 and 0.19 both-clean in the target and cuts the intended lift (robot1 from +14.4 to +10.8 and +4.5 mm/step in training's grasped states), so it is rejected. A alone gives 0.46 and A+B gives 0.65, with training at 0.65-0.66 for all of them. One number needs explaining before I trust the lift: in recorded target states with both handles grasped and the pot still on the table, the original policy has robot0 intending to move down (−10.3 mm/step) where training shows +23.2, and under `best_2` it is still −3.3. Those 242 states are probably dominated by seeds 2 and 21, where robot0 landed on the bar and only got a late, high grasp, so they may be a consequence of bad touchdowns rather than a separate lift failure. I will test that by splitting the states by episode and by robot0's height relative to its handle, and by looking only at the first steps after both grasps form. If normally seated target grasps show positive intended lift under `best_2`, close to training's, the explanation holds. If robot0 pushes down even in well-seated target grasps, there is a third problem I have not addressed.

```python
import numpy as np
def first_both(ph):
    b_ = ph[:, :, 2] & ph[:, :, 3]
    return np.where(b_.any(1), b_.argmax(1), -1), b_
tb_tg_, both_tg_ = first_both(ph_tg_); tb_tr_, both_tr_ = first_both(ph_tr_)
WL_ = [('orig', W_orig), ('B', W_B), ('best_2', W_final2)]
print('TARGET per episode: states with both grasped and not lifted')
for k_, s_ in enumerate(seeds_):
    m_ = both_tg_[k_] & ~ph_tg_[k_, :, 4]
    if m_.sum() == 0: continue
    X_ = obs_tgA[k_][m_]
    z0_ = -X_[:, 15] * 1000; z1_ = -X_[:, 18] * 1000     # gripper height above own handle site (mm)
    line = f'  seed {int(s_):2d} succ {int(suc_[k_])} n={m_.sum():3d} first both t={tb_tg_[k_]:3d} | grip height above handle mm r0 {np.median(z0_):+5.1f} r1 {np.median(z1_):+5.1f} '
    for nm_, Wx_ in WL_:
        i0_, i1_, _, _ = intended(Wx_, X_.astype(np.float32))
        line += f'| {nm_} dz r0 {np.median(i0_[..., 2]) * 1000:+6.1f} r1 {np.median(i1_[..., 2]) * 1000:+6.1f} '
    print(line)
# reference: training grasp seating and lift intent in the first 5 steps after both grasps form
def onset_states(obsA, ph, tb, both, n_after=5):
    Xs = []
    for k_ in range(len(obsA)):
        if tb[k_] < 0: continue
        sl_ = slice(tb[k_], min(tb[k_] + n_after, 500))
        Xs.append(obsA[k_, sl_][both[k_, sl_]])
    return np.concatenate(Xs)
Xon_tr = onset_states(obs_trA, ph_tr_, tb_tr_, both_tr_); Xon_tg = onset_states(obs_tgA, ph_tg_, tb_tg_, both_tg_)
for lab_, X_ in (('TRAIN  first 5 steps after both grasped', Xon_tr), ('TARGET first 5 steps after both grasped', Xon_tg)):
    line = f'{lab_} n={len(X_)}: grip height above handle mm r0 {np.median(-X_[:, 15]) * 1000:+.1f} (p10 {np.percentile(-X_[:, 15], 10) * 1000:+.1f}, p90 {np.percentile(-X_[:, 15], 90) * 1000:+.1f}) r1 {np.median(-X_[:, 18]) * 1000:+.1f} '
    for nm_, Wx_ in WL_:
        i0_, i1_, g0__, g1__ = intended(Wx_, X_.astype(np.float32))
        line += f'| {nm_} dz r0 {np.median(i0_[..., 2]) * 1000:+.1f} (share>0 {np.mean(i0_[..., 2] > 0):.2f}) r1 {np.median(i1_[..., 2]) * 1000:+.1f} (share>0 {np.mean(i1_[..., 2] > 0):.2f}) '
    print(line)
# dependence of r0 lift intent on its seating height, pooled grasped-not-lifted states
for lab_, X_ in (('TRAIN ', obs_trA[both_tr_ & ~ph_tr_[:, :, 4]]), ('TARGET', obs_tgA[both_tg_ & ~ph_tg_[:, :, 4]])):
    z0_ = -X_[:, 15] * 1000
    for lo_, hi_ in [(-40, -10), (-10, -2), (-2, 6), (6, 40)]:
        m_ = (z0_ >= lo_) & (z0_ < hi_)
        if m_.sum() < 5: continue
        line = f'  {lab_} r0 height above handle [{lo_:+d},{hi_:+d}) mm n={m_.sum():3d}: '
        for nm_, Wx_ in WL_:
            i0_, i1_, _, _ = intended(Wx_, X_[m_].astype(np.float32))
            line += f'| {nm_} dz r0 {np.median(i0_[..., 2]) * 1000:+6.1f} r1 {np.median(i1_[..., 2]) * 1000:+6.1f} '
        print(line)
```