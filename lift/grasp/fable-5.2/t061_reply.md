HYPOTHESIS: the cube is about three times heavier in the target environment; it does not centre between the closing fingers, so the policy reads the off-centre cube in its closed hand as a sideways reach error and presses the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The recovery check is only partly reassuring. In its natural recoveries the policy, with the gripper shut on nothing, rises at about 2 mm per step with a7 near +0.2, and a7 falls to about zero once it is 7–10 cm above the cube. With the tilt reading removed the frozen states do start to move and rise, and a7 drifts toward zero as the hand goes up. But the commanded sideways motion is large and has the wrong sign in several cases (+3.5 to +4.8 mm per step in y with the cube at -8 to -13 mm), and the vertical command reverses only 15 mm higher. So removing the tilt columns un-freezes the policy but does not obviously give it the natural recovery. A possible reason is that the other two quaternion components are also unusual for a tipped cube (their combined length is 0.71 instead of 1). I will test this directly: for each frozen state, compare the tilt-removed policy with the original policy shown an equivalent upright cube (tilt components zero, the remaining two rescaled to unit length). I will also check the variant where the hand is higher and open. If the two agree, the tilt-column edit is enough; if they differ, the leftover components matter and the tilt edit alone would not reproduce the recovery behaviour.

```python
def upright_equiv(O):
    O = O.copy()
    zw = O[:, 5:7]; n = np.linalg.norm(zw, axis=1, keepdims=True)
    O[:, 3:5] = 0; O[:, 5:7] = zw / np.maximum(n, 1e-6)
    return O

print('frozen states: (z,w) of cube quat, |(z,w)|; original policy on equivalent upright cube vs tilt-removed policy on the real reading')
for env, i in frozen:
    O = (To if env == 'train' else Go)[i, 460:500]
    Ou = upright_equiv(O)
    a_u = policy_act(W, Ou); v_u = eef_vel(Ou, a_u)
    a_e = policy_act(WE1, O); v_e = eef_vel(O, a_e)
    print(f' {env} ep{i:2d}: quat ({O[0,3]:+.2f},{O[0,4]:+.2f},{O[0,5]:+.2f},{O[0,6]:+.2f}) |zw| {np.linalg.norm(O[0,5:7]):.2f} | upright-equivalent: a7 {a_u[:,7].mean():+.2f} vel ({v_u[:,0].mean():+.1f},{v_u[:,1].mean():+.1f},{v_u[:,2].mean():+.1f}) | tilt removed: a7 {a_e[:,7].mean():+.2f} vel ({v_e[:,0].mean():+.1f},{v_e[:,1].mean():+.1f},{v_e[:,2].mean():+.1f}) | mean |d arm a| {np.abs(a_u[:,:7]-a_e[:,:7]).mean():.2f}')

# sensitivity of the policy to the remaining quat components in ordinary states: rotate the cube yaw reading
def set_yaw(O, psi):
    O = O.copy(); O[:, 3:5] = 0; O[:, 5] = np.sin(psi / 2); O[:, 6] = np.cos(psi / 2); return O
print('\nrange of cube quat (z,w) in training data at t=5: z min %.2f max %.2f, w min %.2f max %.2f' % (To[:, 5, 5].min(), To[:, 5, 5].max(), To[:, 5, 6].min(), To[:, 5, 6].max()))
for gn in ('approach t=30-75', 'pre-close t=76-84', 'train hold'):
    O = grp[gn]; a_b = policy_act(W, O)
    res = []
    for scale in (0.9, 0.71, 0.5):
        O2 = O.copy(); O2[:, 5:7] *= scale
        a2 = policy_act(W, O2); res.append(f'x{scale}: d|arm| {np.abs(a2[:,:7]-a_b[:,:7]).mean():.3f} a7 flips {np.mean(np.sign(a2[:,7])!=np.sign(a_b[:,7])):.3f}')
    print(f'  {gn:20s}: shrinking (z,w): ' + ' | '.join(res))

# natural recovery reference again, with y offsets, to compare directions
On = allTr[nat]; an = policy_act(W, On); vn = eef_vel(On, an)
print('\nnatural closed-on-nothing states: g2c x mean %.0f sd %.0f, y mean %.0f sd %.0f mm; corr(vy, gy) %.2f; corr(vx, gx) %.2f' % (On[:, 7].mean() * 1000, On[:, 7].std() * 1000, On[:, 8].mean() * 1000, On[:, 8].std() * 1000, np.corrcoef(vn[:, 1], On[:, 8])[0, 1], np.corrcoef(vn[:, 0], On[:, 7])[0, 1]))
```