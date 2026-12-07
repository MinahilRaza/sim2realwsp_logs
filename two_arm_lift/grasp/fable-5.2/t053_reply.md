HYPOTHESIS: In the target environment robot0's gripper closes at half speed, so its fingers are still travelling when the network's halved finger-velocity signal stops holding robot0's arm back; robot0's hand rises before its fingers have clamped handle0, giving high, missed or slipping grasps.

Run 52 gives a much sharper picture. In training robot0's hand rise is locked to its own grasp: rise time is 0.99 times the first-grasp0 step plus 7, and it comes 3 to 6 steps after the grasp in the central 80% of episodes. In the target it comes before the grasp (-1 to -8 steps) in 9 of 17 episodes, including failures 11, 56, 68, 73 and 79. Robot1 is different: even in training it starts rising a median 4.5 steps before robot0's grasp when it clamps first (26 episodes, 92% success), and in the target it rose about 10 steps early with 4 degrees of tilt in seeds 0, 1, 4 and 6, all of which succeeded because robot0 waited for its own grasp. So robot1's early lift is tolerated and robot0's premature rise is the consistent failure correlate, which is the mechanism my edit addresses. The remaining question is whether the edit holds robot0 down in the harder target situation where robot1 is already lifting. I will take recorded target states where robot0's fingers are travelling, its hand has not yet risen, and robot1 either has or has not started rising, and compare robot0's lift command for scales 1, 1.5, 2, 2.5 and 3 with the training reference in the same condition. The edit is adequate if the scale-2 numbers match the training reference in both conditions.

```python
def run_min(z):  # running minimum since step 0
    return np.minimum.accumulate(z, axis=-1)
def cond_states(O_, c0_, c1_, ph_, vthr):
    z0 = O_[..., 56]; z1 = O_[..., 106]
    r0up = z0 - run_min(z0); r1up = z1 - run_min(z1)
    t = np.arange(500)[None, :].repeat(O_.shape[0], 0)
    trav = (O_[..., 67] < -vthr) & (O_[..., 68] > vthr) & (c0_ < 0.99) & (t < 200) & (np.linalg.norm(O_[..., 13:16], axis=-1) < 0.06)
    notrisen = r0up < 0.002
    return trav & notrisen, r1up
variantsS = {'orig': W, 'A1.5': make_A(1.5), 'A2': A2, 'A2.5': A25, 'A3': A3_}
for nm, O_, c0_, c1_, ph_, vthr in [('train', obs_tr, c0_tr, c1_tr, ph_tr, 0.03), ('target', obs_tg, c0_tg, c1_tg, ph_tg, 0.015)]:
    base_m, r1up = cond_states(O_, c0_, c1_, ph_, vthr)
    for cn, m in [('r1 not rising (<2mm)', base_m & (r1up < 0.002)), ('r1 rising 2-8mm', base_m & (r1up >= 0.002) & (r1up < 0.008)), ('r1 risen >8mm', base_m & (r1up >= 0.008))]:
        S = O_[m]
        if len(S) == 0: print(nm, cn, 'n=0'); continue
        line = f"{nm:6s} {cn:22s} n={len(S):4d} eps={len(set(np.where(m)[0])):3d} gap0 {1000 * (S[:, 65] - S[:, 66]).mean():5.1f} | lift0 cmd mean (frac>5): "
        use = variantsS if nm == 'target' else {'orig': W, 'A2': A2}
        for vn, Wd in use.items():
            l = lift0_of(Wd, S); line += f"{vn} {l.mean():6.1f} ({np.mean(l > 5):.2f})  "
        l1_ = lift1_of(W, S); line += f"| lift1 orig {l1_.mean():5.1f}"
        print(line)
# split target r0-not-risen travelling states by finger gap to see where in the closing the gate weakens
base_m, r1up = cond_states(obs_tg, c0_tg, c1_tg, ph_tg, 0.015)
gap_tg = obs_tg[..., 65] - obs_tg[..., 66]
base_mtr, _ = cond_states(obs_tr, c0_tr, c1_tr, ph_tr, 0.03); gap_tr = obs_tr[..., 65] - obs_tr[..., 66]
print('by gap0 bin (mm): target lift0 orig / A2 / A2.5 / A3 || train lift0 orig')
for lo, hi in [(65, 80), (55, 65), (45, 55), (35, 45), (25, 35), (0, 25)]:
    m = base_m & (gap_tg * 1000 >= lo) & (gap_tg * 1000 < hi); mt = base_mtr & (gap_tr * 1000 >= lo) & (gap_tr * 1000 < hi)
    if m.sum() == 0: continue
    S = obs_tg[m]; St = obs_tr[mt]
    print(f"  gap [{lo},{hi})  target n={len(S):3d}: " + ' / '.join(f"{lift0_of(Wd, S).mean():6.1f} ({np.mean(lift0_of(Wd, S) > 5):.2f})" for Wd in [W, A2, A25, A3_]) + f" || train n={len(St):3d}: {lift0_of(W, St).mean():6.1f} ({np.mean(lift0_of(W, St) > 5):.2f})")
```