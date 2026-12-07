HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold; a residual weak bin (robot1, yaw ≥ 40°) comes from the wider body under its outer finger.

The notes are now up to date through run 90, and the tools show I can build initial states for any pot growth with `target_init_from_train(o, db)`. I will use that for a robustness sweep: pot growth of 0, 7, 14, 21 and 28 mm (the target is 14 mm), scoring the original, B only, `best_1` and `best_2` in the predictor at each size. Component B scales itself with the size signal, while the delay A is fixed, so this tests whether the pair degrades gracefully away from the one size it was calibrated on. I expect the original to fall steadily with size and the edit to stay well above it at 7-21 mm. If the edit collapses at 7 mm or 21 mm, it is tuned to the single recorded size and I should look for a more size-aware delay.

```python
import numpy as np
def eval_size(Wx, db_, n_steps=300):
    fnx = lambda o: policy_act(Wx, o.astype(np.float32))
    b_ = 0.07 + db_
    o_init = target_init_from_train(init_R, db=db_) if db_ > 0 else init_R
    P_, A__ = free_rollout_freeze(fnx, o_init, n_steps, b_, freeze=True)
    tds = [touchdown(P_, r, b_) for r in (0, 1)]
    clean = [(td['t'] >= 0) & (td['sd'] > 0.004) for td in tds]
    tm = [np.median(td['t'][td['t'] >= 0]) for td in tds]
    nd = [np.mean(td['t'] < 0) for td in tds]
    return clean, tm, nd
# consistency check: db=0.014 must reproduce eval_cand's TARGET numbers
print('max |init_T - target_init_from_train(init_R, 0.014)| =', float(np.abs(init_T - target_init_from_train(init_R, db=0.014)).max()))
SIZE = {}
print('pot growth mm | weights: clean r0 / r1 / both (touch step r0/r1, not-down share)')
for db_ in [0.0, 0.007, 0.014, 0.021, 0.028]:
    line = f'  {db_*1000:4.0f} mm '
    for nm_, Wx_ in [('orig', W_orig), ('B', W_B), ('best_1', W_final1), ('best_2', W_final2)]:
        cl_, tm_, nd_ = eval_size(Wx_, db_)
        SIZE[(db_, nm_)] = cl_
        line += f'| {nm_}: {cl_[0].mean():.2f}/{cl_[1].mean():.2f}/{(cl_[0] & cl_[1]).mean():.2f} (t {tm_[0]:.0f}/{tm_[1]:.0f}, nd {max(nd_):.2f}) '
    print(line)
# size signal that B reads at each growth
for db_ in [0.0, 0.007, 0.014, 0.021, 0.028]:
    o_ = target_init_from_train(init_R, db=db_) if db_ > 0 else init_R
    s_ = (0.5 * (o_[:, 9] + o_[:, 12]) - o_[:, 2] - 0.06) / DB
    print(f'  growth {db_*1000:.0f} mm: size signal s = {s_.mean():.2f}')
```