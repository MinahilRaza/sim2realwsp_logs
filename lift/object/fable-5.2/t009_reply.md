HYPOTHESIS: The target cube is larger and about five times heavier (the standstill action on joints 1, 3 and 5 during a hold is 4.7-5.5 times the training value), and because the policy holds height with a finite-gain feedback, the heavier load pulls the hover about 1 cm lower, to the edge of the 0.84 m success height; a finger collision with the larger cube during descent is a secondary failure.

The joint-motion model fits very well (r2 above 0.99) and its response to action is the same in both environments, so the arm and controller are unchanged. The constant term is what differs: the action needed to stand still while holding is -0.118 on joint 1 in the target against -0.025 in training, +0.058 against +0.011 on joint 3 and +0.059 against +0.013 on joint 5, a ratio of roughly 5. In free motion before the grasp the two environments are identical. That is a direct measurement of a load about five times heavier, more than the 1.6 times expected from the volume increase alone, so the cube is also denser. The binned mean actions are flat with height, as they must be in quasi-static equilibrium, so they do not reveal the policy's own height feedback. To find that feedback I will run counterfactual forward passes on recorded hold states: shift cube z, gripper-to-cube z, end-effector z and a consistent whole-arm lift (using a Jacobian from joint to end-effector motion estimated by regression on the data), and measure the change in a scalar lift command. This shows which inputs the policy uses to regulate height and how stiff that regulation is, which decides between a set-point edit, a gain edit and a load feedforward.

```python
# Jacobian d eef_pos / d q estimated from data in hold-like configurations (all steps t>=95 where arm near hold pose)
def jac_fit(o, mk):
    dq = (o[:, 1:, 10:17] - o[:, :-1, 10:17])
    de = (o[:, 1:, 45:48] - o[:, :-1, 45:48])
    m = mk[:, :-1] & mk[:, 1:]
    J, *_ = lstsq(dq[m], de[m], rcond=None)   # de = dq @ J  -> J [7,3]
    pred = dq[m] @ J
    r2 = 1 - ((de[m] - pred) ** 2).sum(0) / ((de[m] - de[m].mean(0)) ** 2).sum(0)
    return J.T, r2   # [3,7]
J_tr, r2_tr = jac_fit(tr['obs'], hold_tr2)
J_tg, r2_tg = jac_fit(tg['obs'], hold_tg2)
print('Jacobian (rows x,y,z; cols joints) train hold, r2', r2_tr.round(3)); print(J_tr.round(3))
print('Jacobian target hold, r2', r2_tg.round(3)); print(J_tg.round(3))
Jz = J_tr[2]
print('Jz', Jz.round(3))

# scalar lift command u = Jz . a[0:7]  (m of eef height per rad of commanded joint motion, times action)
a_eq_tr = res['hold_train'][:, 3]; a_eq_tg = res['hold_target'][:, 3]
print('lift command needed to stand still: train %.4f  target %.4f (ratio %.2f)' % (Jz @ a_eq_tr, Jz @ a_eq_tg, (Jz @ a_eq_tg) / (Jz @ a_eq_tr)))

W = {n: load_original(n) for n in NAMES}
def lift_cmd(Wd, obs):
    out = policy_forward(Wd, obs)[-1]
    return np.clip(out[:, :7], -1, 1) @ Jz, out

def perturb(obs, kind, d):
    o = obs.copy()
    if kind == 'cube_z': o[:, 2] += d
    elif kind == 'g2c_z': o[:, 9] += d
    elif kind == 'cube_z+g2c_z': o[:, 2] += d; o[:, 9] += d
    elif kind == 'eef_z': o[:, 47] += d
    elif kind == 'eef_z-g2c_z': o[:, 47] += d; o[:, 9] -= d
    elif kind == 'eef_z+cube_z': o[:, 47] += d; o[:, 2] += d
    elif kind == 'joints': 
        dq = np.linalg.pinv(J_tr) @ np.array([0, 0, d])
        o[:, 10:17] += dq; o[:, 17:24] = np.cos(o[:, 10:17]); o[:, 24:31] = np.sin(o[:, 10:17])
    elif kind == 'full_lift':
        dq = np.linalg.pinv(J_tr) @ np.array([0, 0, d])
        o[:, 10:17] += dq; o[:, 17:24] = np.cos(o[:, 10:17]); o[:, 24:31] = np.sin(o[:, 10:17])
        o[:, 47] += d; o[:, 2] += d
    return o

kinds = ['cube_z', 'g2c_z', 'cube_z+g2c_z', 'eef_z', 'eef_z-g2c_z', 'eef_z+cube_z', 'joints', 'full_lift']
for nm, obs in [('train hold', tr['obs'][hold_tr2]), ('target hold', tg['obs'][hold_tg2])]:
    u0, out0 = lift_cmd(W, obs)
    print('\n%s: n=%d baseline lift cmd mean %.4f ; mean clipped a1,a3,a5 = %s' % (nm, len(obs), u0.mean(), np.clip(out0[:, [1, 3, 5]], -1, 1).mean(0).round(3)))
    print('  kind            d=-10mm   -5mm    +5mm   +10mm   (change in mean lift command) | slope per m | d a1,a3,a5 at +10mm')
    for k in kinds:
        ch = []
        for d in [-0.010, -0.005, 0.005, 0.010]:
            u, out = lift_cmd(W, perturb(obs, k, d))
            ch.append(u.mean() - u0.mean())
        da = (np.clip(out[:, [1, 3, 5]], -1, 1) - np.clip(out0[:, [1, 3, 5]], -1, 1)).mean(0)
        print('  %-14s %+.4f %+.4f %+.4f %+.4f | %+7.2f | %s' % (k, ch[0], ch[1], ch[2], ch[3], (ch[3] - ch[0]) / 0.02, da.round(3)))
```