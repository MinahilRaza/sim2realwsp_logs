HYPOTHESIS: In the target environment robot0's gripper closes at half speed, so robot0's fingers are still travelling when the lift begins; robot1 clamps on time and starts lifting handle1 alone, and robot0's arm follows before it has clamped, which tilts the pot and gives missed or slipping grasps on handle0.

Run 47 quantifies the second mechanism. In training, with robot1 clamped and the pot on the table, robot1's lift command averages +1.3 to +3.3 mm/step while robot0's gripper command is below 0.3, and +15.7 once it reaches 1. In the target the same command is already +13.2 at robot0 gripper command -0.3 to 0.3 and +19.6 at 0.3 to 0.99, so robot1 lifts well before robot0 has clamped. The counterfactuals show robot1's lift barely reads robot0's finger state (doubling the velocity: 14.5 to 14.0; forcing gap open and velocity zero: 13.3), so my edit does not delay robot1. It does move robot0's own lift command on those states from +4.9 to -6.1 (49% to 27% above 5 mm/step). So robot1's "wait for the other arm" in training must come from another input, and in the target that input says "go" too early. I will find it by group patching on training data: swap one observation group at a time between a waiting state (robot1 clamped, robot0 not yet closed) and a lifting state of the same episode, and measure the change in both lift commands. The group with the largest effect on robot1's lift is the pathway to examine for the target.

```python
groups = {'pot_pos': [0, 1, 2], 'pot_quat': [3, 4, 5, 6], 'handle0': [7, 8, 9], 'handle1': [10, 11, 12], 'g0_to_h0': [13, 14, 15], 'g1_to_h1': [16, 17, 18],
          'r0_jpos(+cos,sin)': list(range(19, 40)), 'r0_jvel': list(range(40, 47)), 'r0_jacc': list(range(47, 54)), 'r0_eef_pos': [54, 55, 56], 'r0_eef_quat(s)': list(range(57, 65)),
          'r0_grip_qpos': [65, 66], 'r0_grip_qvel': [67, 68],
          'r1_jpos(+cos,sin)': list(range(69, 90)), 'r1_jvel': list(range(90, 97)), 'r1_jacc': list(range(97, 104)), 'r1_eef_pos': [104, 105, 106], 'r1_eef_quat(s)': list(range(107, 115)),
          'r1_grip_qpos': [115, 116], 'r1_grip_qvel': [117, 118]}
rng = np.random.RandomState(0)
mT = sel_states(obs_tr, c0_tr, c1_tr, ph_tr)
l1_tr_all = lift_from_out(raw_all(W, obs_tr))[1]; l0_tr_all = lift_from_out(raw_all(W, obs_tr))[0]
pairsW, pairsL = [], []
for e in range(100):
    wi = np.where(mT[e] & (c0_tr[e] < 0.3))[0]; li = np.where(mT[e] & (c0_tr[e] >= 0.99))[0]
    if len(wi) == 0 or len(li) == 0: continue
    li = li[li > wi.min()]
    if len(li) == 0: continue
    for _ in range(6):
        pairsW.append(obs_tr[e, rng.choice(wi)]); pairsL.append(obs_tr[e, rng.choice(li[:8])])
SW, SL = np.array(pairsW), np.array(pairsL)
print('pairs', len(SW), ' waiting: lift1 %.1f lift0 %.1f | lifting: lift1 %.1f lift0 %.1f' % (lift1_of(W, SW).mean(), lift0_of(W, SW).mean(), lift1_of(W, SL).mean(), lift0_of(W, SL).mean()))
res_p = []
for g, idx in groups.items():
    a = SW.copy(); a[:, idx] = SL[:, idx]      # put lifting-state group into waiting state
    b = SL.copy(); b[:, idx] = SW[:, idx]      # put waiting-state group into lifting state
    res_p.append((g, lift1_of(W, a).mean() - lift1_of(W, SW).mean(), lift1_of(W, b).mean() - lift1_of(W, SL).mean(),
                  lift0_of(W, a).mean() - lift0_of(W, SW).mean(), lift0_of(W, b).mean() - lift0_of(W, SL).mean()))
print(f"{'group':20s} | d lift1 (L->W) | d lift1 (W->L) | d lift0 (L->W) | d lift0 (W->L)")
for r_ in sorted(res_p, key=lambda r_: -abs(r_[1]) - abs(r_[2])):
    print(f"{r_[0]:20s} | {r_[1]:8.1f}       | {r_[2]:8.1f}       | {r_[3]:8.1f}       | {r_[4]:8.1f}")
```