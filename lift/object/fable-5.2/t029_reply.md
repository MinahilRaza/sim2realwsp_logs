HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier; three effects of modest size add up to a hover about 1 cm lower (load against the policy's finite-gain height feedback, posture following the wider finger opening, cube sitting lower in the fingers), which leaves the cube at the edge of the 0.84 m success height, most of all in corner-to-corner grasps; in addition the policy's sideways alignment leaves the grip site up to 1.6 cm short of cubes on the +y side, a weakness that exists in training too and that the larger cube makes more frequent and harder to recover from.

The edit is saved and verified: only the seven arm entries of column 125 in W2 and the seven arm entries of b2 changed, the saved policy reproduces the evaluated candidate exactly, and the predicted hover is unchanged (target mean 0.864 m, lowest 0.854 m). A copy is in /work/best_1. One target behaviour is still unexplained: late first lifts that are not collisions. Episode 5 lifts at step 182 against 103 in training, and episode 3 at 127 against 99. A late lift is not a failure by itself, but if the policy sometimes waits with the cube between its fingers, the same mechanism could produce episodes that never lift, and the boost might or might not help there because it only acts once unit 125 is on. I will trace episodes 5 and 3 between closing and lift-off: finger opening, cube position in the hand, unit 125, the lift command of the original and the edited policy, and the gripper command. If the stall happens with unit 125 off and the fingers already stopped on the cube, it is a recognition problem tied to the wider finger reading; if the cube is being pushed or slipping, it is a grasp-geometry problem.

```python
Wcur = current_weights()
def stall_trace(e, ts):
    o = tg['obs'][e]; a = tg['actions'][e]
    x, pre0, h0, pre1, h1, out = policy_forward(W, o)
    a_new = np.clip(policy_forward(Wcur, o)[-1], -1, 1)
    print('--- TARGET ep %d: first lift %d (train twin %d); cube rest pos (%.4f, %.4f), half %.4f' % (e, cl_tg.first_lift[e], cl_tr.first_lift[e], np.median(o[20:40, 0]), np.median(o[20:40, 1]), np.median(o[20:40, 2]) - 0.8))
    print('   t  cube_x  cube_y  cube_z  eef_z   g2c_x   g2c_y   g2c_z   open   a7   h125  lift_orig lift_edit | a1    a3    a5')
    for t in ts:
        print('  %3d  %+.4f %+.4f %.4f %.4f %+.4f %+.4f %+.4f %.4f %+.2f %+.2f  %+.3f    %+.3f   | %+.2f %+.2f %+.2f' % (
            t, o[t, 0], o[t, 1], o[t, 2], o[t, 47], o[t, 7], o[t, 8], o[t, 9], o[t, 56] - o[t, 57], a[t, 7], h1[t, 125], a[t, :7] @ Jz, a_new[t, :7] @ Jz, a[t, 1], a[t, 3], a[t, 5]))

stall_trace(5, [84, 86, 88, 90, 92, 94, 96, 98, 100, 104, 108, 112, 116, 120, 126, 132, 138, 144, 150, 156, 162, 168, 172, 176, 180, 184, 190])
stall_trace(3, [78, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98, 100, 104, 108, 112, 116, 120, 124, 128, 134])
# how the same initial states went in training (for comparison of the cube pose at grasp)
for e in [5, 3]:
    o = tr['obs'][e]; t0 = int(cl_tr.t_close[e])
    print('TRAIN ep %d: close at %d, first lift %d; opening at t_close+8: %.4f ; g2c at lift %s' % (e, t0, cl_tr.first_lift[e], o[t0 + 8, 56] - o[t0 + 8, 57], o[int(cl_tr.first_lift[e]), 7:10].round(4)))
```