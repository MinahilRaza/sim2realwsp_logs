HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out; the policy's approach is one fixed diagonal motion timed for the training geometry, so from the same home pose it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls; its absolute hold height also leaves a thinner lift margin.

Run 57 showed that no h1 unit is a clean phase gate: every unit has a late-phase standard deviation of at least 0.2, and directions restricted to the best 5 to 80 units are no quieter (late sd 0.09 to 0.18) and decay too slowly (still 0.5 in the close phase). So the full class-mean direction `d_B` is the best linear readout available. Its hold spread splits into a between-episode sd of 0.053 and a within-episode sd of 0.066, which at gamma 3.26 means a static per-episode shoulder offset of about 0.17 for robot0 and jitter of about 0.21 on top of the natural 0.23. Given the measured height stiffness, I estimate the static part shifts the hold height by roughly 1 cm (one sd), acceptable against a hold margin of about 4 cm once B is in place. Now I build the candidate approach edit on top of B: gammas equal to the median early shoulder pre-clip under B (hover level zero, the principled value), direction `d_B`. I test it in the predictor at strengths 0.85, 1.0 and 1.15, and repeat the hold check from run 54. It passes if the target clean-touchdown shares are at least those of the earlier edit (0.71 / 0.79), training stays near 0.71 / 0.89, deadlocks stay rare, and the lift and hold effort no longer drops.

```python
PCB_tr = preclip_of(W_B, obs_tr).reshape(100, 500, 16); PCB_tgB = preclip_of(W_B, obs_tg).reshape(20, 500, 16)
gamB = {}
for r in (0, 1):
    j = 8 * r + 1
    e_tr = np.median(PCB_tr[:, 3:13, j]); e_tg = np.median(PCB_tgB[:, 3:13, j])
    gamB[r] = 0.5 * (e_tr + e_tg) / 1.0
    print(f'robot{r}: median early (t3-12) shoulder pre-clip under B: train {e_tr:.2f}, target {e_tg:.2f} -> gamma {gamB[r]:.2f} (old {gam0[r]:.2f})')
def make_AB(x=1.0, d=d_B, m=mref_B, g=gamB):
    return edit_shoulder_dir(W_B, d, m, {r: x * g[r] for r in (0, 1)})
RES2 = {}
for x_ in (0.85, 1.0, 1.15):
    RES2[x_] = eval_cand(f'A(d_B)+B x{x_}', make_AB(x_))
W_AB2 = make_AB(1.0)
hold_report('TARGET recorded hold states', oh_t, (('orig', W_orig), ('B', W_B), ('A(d_B)+B', W_AB2)))
hold_report('TRAIN recorded hold states', oh_r, (('orig', W_orig), ('B', W_B), ('A(d_B)+B', W_AB2)))
# footprint on recorded grasped phases: change of shoulder pre-clip relative to B alone
for lab, obs_, M_, PCb in (('train', obs_tr, M_tr, PCB_tr), ('target', obs_tg, M_tg, PCB_tgB)):
    pcn = preclip_of(W_AB2, obs_).reshape(obs_.shape[0], 500, 16)
    for k in ('grasp', 'lift', 'hold'):
        d0_ = (pcn - PCb)[M_[k]][:, 1]; d1_ = (pcn - PCb)[M_[k]][:, 9]
        print(f'  {lab:6s} {k:5s}: shoulder pre-clip change r0 {pct(d0_)} | r1 {pct(d1_)}')
```