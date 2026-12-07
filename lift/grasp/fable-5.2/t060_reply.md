HYPOTHESIS: the cube is about three times heavier in the target environment; it does not centre between the closing fingers, so the policy reads the off-centre cube in its closed hand as a sideways reach error and presses the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The equilibrium model predicts that G1 turns the episode 6 stall into a lift. With the heavy cube the stable height moves from "none above the stall" to 44.6 mm, and to 47.4 mm if a load feed-forward equal to the measured extra weight is added; the feed-forward alone gives only 38.2 mm, still a failure. Normal holds move by under 0.3 mm with G1 and by about +2 mm with the feed-forward. In the training rollouts G1 changes arm actions by 0.03 or less on average in every window. The only episodes with large changes around the grasp are 16, 18 and 37 – exactly the tilted-pinch cases – so the edit is selective for the mechanism.

The third failure type is the frozen policy after the cube tips onto another face. Before the restart I found that removing the tilt reading un-freezes these states, but I did not check that what follows resembles the policy's own recovery. I will now compare three things: what the policy naturally does in training when its gripper has closed on nothing above an upright cube (it recovers from these); what the tilt-removed policy does in the eight frozen states; and how the tilt-removed policy's gripper command and motion change as the hand is moved up in steps from the frozen pose. If the tilt-removed policy in a frozen state acts like the natural recovery (rise, open, come back down), that supports the edit; if it produces something unrelated, the edit only trades one dead end for another.

```python
def with_tilt(Wb, s):
    Wn = {k: v.copy() for k, v in Wb.items()}; Wn['W0'][:, 3:5] *= s; return Wn

# natural recovery states in training: gripper closed on nothing (opening < 6 mm), cube resting upright on the table
allTr = To.reshape(-1, 60); aTr = Ta.reshape(-1, 8)
nat = (opening(allTr) < 6) & (allTr[:, 2] < 0.8225) & (tilt_deg(allTr) < 5)
print('natural "closed on nothing, cube upright on table" states in training: n =', nat.sum(), 'from episodes', np.unique(np.argwhere(nat.reshape(100, 500))[:, 0]).tolist())
On = allTr[nat]; an = policy_act(W, On); vn = eef_vel(On, an)
for lo, hi in [(-100, -70), (-70, -55), (-55, -45), (-45, -35), (-35, -20)]:
    m = (On[:, 9] * 1000 >= lo) & (On[:, 9] * 1000 < hi)
    if m.sum(): print(f'   g2c z in [{lo},{hi}) mm: n={m.sum():3d} a7 mean {an[m,7].mean():+.2f} (frac<0 {np.mean(an[m,7]<0):.2f}) | commanded velocity mm/step x {vn[m,0].mean():+.2f} y {vn[m,1].mean():+.2f} z {vn[m,2].mean():+.2f} | mean |arm a| {np.abs(an[m,:7]).mean():.2f}')

# hand-only vertical move: cube stays, hand moves by dz
def move_hand(O, dz, iters=3):
    O2 = O.copy(); cube = O[:, 0:3].copy()
    O2, _ = shift_states(O2, dz, iters=iters)       # moves hand and cube together
    O2[:, 0:3] = cube; O2[:, 7:10] = cube - O2[:, 45:48]
    return O2

frozen = [('train', 8), ('train', 22), ('train', 57), ('train', 65), ('train', 84), ('train', 86), ('train', 89), ('target', 15)]
WE1 = with_tilt(W, 0.0)
print('\nfrozen states (last 40 steps): original vs tilt-reading removed; then hand moved up by 15 / 30 mm with tilt removed')
for env, i in frozen:
    O = (To if env == 'train' else Go)[i, 460:500]
    a_o = policy_act(W, O); v_o = eef_vel(O, a_o)
    line = f' {env} ep{i:2d}: opening {opening(O).mean():4.1f} g2c mm ({O[:,7].mean()*1000:+4.0f},{O[:,8].mean()*1000:+4.0f},{O[:,9].mean()*1000:+4.0f}) | original a7 {a_o[:,7].mean():+.2f} vel ({v_o[:,0].mean():+.1f},{v_o[:,1].mean():+.1f},{v_o[:,2].mean():+.1f})'
    for dz in (0, 0.015, 0.030):
        Om = move_hand(O, dz) if dz > 0 else O
        a_e = policy_act(WE1, Om); v_e = eef_vel(Om, a_e)
        line += f' | +{int(dz*1000):2d}mm: a7 {a_e[:,7].mean():+.2f} vel ({v_e[:,0].mean():+.1f},{v_e[:,1].mean():+.1f},{v_e[:,2].mean():+.1f})'
    print(line)

# and with the gripper open (as it would be after re-opening): does the tilt-removed policy descend towards the cube?
print('\nsame frozen states, tilt removed, hand +30 mm and gripper set fully open:')
for env, i in frozen:
    O = (To if env == 'train' else Go)[i, 460:500]
    Om = move_hand(O, 0.030); Om[:, 56] = 0.04; Om[:, 57] = -0.04; Om[:, 58:60] = 0
    a_e = policy_act(WE1, Om); v_e = eef_vel(Om, a_e); a_o = policy_act(W, Om); v_o = eef_vel(Om, a_o)
    print(f' {env} ep{i:2d}: g2c mm ({Om[:,7].mean()*1000:+4.0f},{Om[:,8].mean()*1000:+4.0f},{Om[:,9].mean()*1000:+4.0f}) | tilt removed: a7 {a_e[:,7].mean():+.2f} vel ({v_e[:,0].mean():+.1f},{v_e[:,1].mean():+.1f},{v_e[:,2].mean():+.1f}) | original: a7 {a_o[:,7].mean():+.2f} vel ({v_o[:,0].mean():+.1f},{v_o[:,1].mean():+.1f},{v_o[:,2].mean():+.1f})')
```