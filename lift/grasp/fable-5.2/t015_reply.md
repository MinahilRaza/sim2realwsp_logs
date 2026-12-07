HYPOTHESIS: the cube is roughly three times heavier in the target environment; in the hold the policy behaves like a soft spring around its preferred posture (about 0.023 action units on joint 1 per millimetre of height), so the extra static load on joints 1, 3 and 5 shifts the equilibrium posture downward and outward, and grasps or stalls that would sit above 0.84 m with the light cube end up at or below it.

The probe gave a clean, nearly linear restoring response: moving gripper and cube together 5 mm down changes the cycle-averaged action by -0.115 on joint 1, +0.014 on joint 3 and -0.020 on joint 5, the same in training and target states. So the policy does regulate height, but softly, and the three loaded joints have different stiffnesses; joint 3's response is small and joint 5's has the unhelpful sign, so the posture drifts (in target episode 1 the gripper moved about 1 cm outward in x and 4 mm down during the hold). I will now compute the equilibrium explicitly: for recorded held states, displace gripper plus cube on a grid of x and z offsets, compute the net drive on each joint (policy mean action plus the inferred load, with training load and with target load), convert to gripper velocity through the kinematic Jacobian, and find where it vanishes. If the model predicts the observed lower equilibrium for the target load and returns to the training equilibrium when the load difference is cancelled at the outputs, then a payload feed-forward on joints 1, 3 and 5 is a justified repair; I will also run this on the episode 6 stall states to see whether cancelling the extra load would raise that stall above 0.84 m.

```python
alpha = np.array([res[j][0][0] for j in range(7)])        # rad per action unit per step (free-motion response)
# loads in action units, averaged over several steady holds (from the response model)
def mean_load(O, A, eps, lo=200, hi=498):
    Ls = []
    for e in eps:
        if (O[e, lo:hi + 2, 2] > 0.84).all():
            Ls.append(joint_load(O, A, e, lo, hi))
    return np.array(Ls)
LT = mean_load(To, Ta, range(100)); LG = mean_load(Go, Ga, range(20))
L_train, L_target = LT.mean(axis=0), LG.mean(axis=0)
print('steady-hold load per joint (action units): train  mean', L_train, '\n   std', LT.std(axis=0), 'n', len(LT))
print('                                           target mean', L_target, '\n   std', LG.std(axis=0), 'n', len(LG))
dL = L_target - L_train
print('extra load in target (action units):', dL)
print('ratio target/train on joints 1,3,5:', L_target[[1, 3, 5]] / L_train[[1, 3, 5]])

def shift_xz(obs, dx, dz):
    out = obs.copy()
    for i in range(len(obs)):
        q = obs[i, 10:17]
        Jf = jac(q)[:, [1, 3, 5]]
        dq = np.linalg.pinv(Jf[[0, 2], :]) @ np.array([dx, dz])
        qn = q.copy(); qn[[1, 3, 5]] += dq
        out[i, 10:17] = qn; out[i, 17:24] = np.cos(qn); out[i, 24:31] = np.sin(qn)
        dp = (fk(qn) - fk(q))[0]
        out[i, 45:48] = obs[i, 45:48] + dp
        out[i, 0:3] = obs[i, 0:3] + dp
    return out

def net_velocity(Wd, S, L, bias=None):
    """mean eef (vx, vz) in mm/step predicted from policy mean action + load, for states S"""
    a = np.clip(act_raw(Wd, S), -1, 1)[:, :7].mean(axis=0)
    drive = alpha * (a + L)
    Jm = np.mean([jac(s[10:17]) for s in S[:40]], axis=0)
    v = Jm @ drive
    return v[0] * 1000, v[2] * 1000, a

sub = SG[:150]   # target held states
print('\nTARGET held states: predicted mean gripper velocity (mm/step) vs rigid vertical offset')
print('  dz mm | with target load: vx  vz | with training load: vx  vz | mean a1 a3 a5')
for dz in [-0.015, -0.010, -0.005, 0.0, 0.005, 0.010, 0.015]:
    S = shift_xz(sub, 0.0, dz)
    vxg, vzg, a = net_velocity(W, S, L_target)
    vxt, vzt, _ = net_velocity(W, S, L_train)
    print(f'  {dz*1000:+6.1f} | {vxg:+.4f} {vzg:+.4f} | {vxt:+.4f} {vzt:+.4f} | {a[1]:+.4f} {a[3]:+.4f} {a[5]:+.4f}')
print('  dx mm (dz=0) | target load: vx vz | training load: vx vz')
for dx in [-0.02, -0.01, 0.0, 0.01, 0.02]:
    S = shift_xz(sub, dx, 0.0)
    vxg, vzg, a = net_velocity(W, S, L_target)
    vxt, vzt, _ = net_velocity(W, S, L_train)
    print(f'  {dx*1000:+6.1f} | {vxg:+.4f} {vzg:+.4f} | {vxt:+.4f} {vzt:+.4f} | {a[1]:+.4f} {a[3]:+.4f} {a[5]:+.4f}')
```