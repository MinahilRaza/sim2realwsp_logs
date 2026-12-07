HYPOTHESIS: The target handle lever is about 70% of the training size (about 45 mm shorter, tip 20 mm before the handle site) while handle_pos is unchanged, so the policy's palm lands beyond the lever tip, catches only its end, and slides off before the latch releases.

Run 17 validates the remembered Panda kinematics exactly: eef_pos minus my forward kinematics is the constant (-0.56, 0, 0.912) with zero scatter in both environments, and the eef frame is link 7 rotated by -45° about z. So I can now turn joint actions into commanded hand motion and build fully consistent "what if the hand were displaced" observations (joint angles, their cos/sin, eef_pos and both relative vectors updated together). Next I will build this counterfactual tool and use it on the original policy first. For training states in the turn phase I displace the hand by -6 to +6 cm along the lever and compute the commanded hand velocity along the lever. I expect a restoring field (displaced outward gives a command inward), which defines the policy's placement target and its stiffness. That is the baseline against which an input edit can be judged: a good edit should make the policy at a hand position 45 mm inboard act as the original does at its normal position.

```python
def fk_full(qs):
    p, R7 = fk(qs)
    return p + BASE, R7
def jac6(qs, h=1e-5):
    p0, R0 = fk_full(qs)
    N_ = qs.shape[0]; J = np.zeros((N_, 6, 7))
    for j in range(7):
        q2 = qs.copy(); q2[:, j] += h
        p1, R1 = fk_full(q2)
        J[:, :3, j] = (p1 - p0) / h
        dR = np.einsum('nij,nkj->nik', R1, R0)            # R1 R0^T ~ I + skew(w h)
        J[:, 3, j] = (dR[:, 2, 1] - dR[:, 1, 2]) / (2 * h)
        J[:, 4, j] = (dR[:, 0, 2] - dR[:, 2, 0]) / (2 * h)
        J[:, 5, j] = (dR[:, 1, 0] - dR[:, 0, 1]) / (2 * h)
    return J, p0, R0
def ik_displace(qs, disp, iters=4):
    # move grip site by disp (world) keeping orientation; min-norm joint change
    q = qs.copy(); p_goal = fk_full(qs)[0] + disp; R_goal = fk_full(qs)[1]
    for _ in range(iters):
        J, p, R = jac6(q)
        dR = np.einsum('nij,nkj->nik', R_goal, R)
        w = 0.5 * np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], -1)
        err = np.concatenate([p_goal - p, w], -1)
        Jp = np.linalg.pinv(J)
        q = q + np.einsum('nij,nj->ni', Jp, err)
    return q
def cf_obs(O, disp):
    O2 = O.copy()
    q2 = ik_displace(O[:, 14:21], disp)
    O2[:, 14:21] = q2; O2[:, 21:28] = np.cos(q2); O2[:, 28:35] = np.sin(q2)
    E2 = fk_full(q2)[0]
    O2[:, 49:52] = E2; O2[:, 10:13] = O[:, 3:6] - E2; O2[:, 7:10] = O[:, 0:3] - E2
    return O2
def cart_cmd(Wd, O):
    a = policy_act(Wd, O)
    J, _, _ = jac6(O[:, 14:21])
    return np.einsum('nij,nj->ni', J, 0.05 * a[:, :7]), a

# sanity checks of the observation conventions and of the counterfactual builder
print('cos/sin fields consistent:', np.abs(O_all[:, 21:28] - np.cos(O_all[:, 14:21])).max(), np.abs(O_all[:, 28:35] - np.sin(O_all[:, 14:21])).max())
print('h2e = handle - eef:', np.abs(O_all[:, 10:13] - (O_all[:, 3:6] - O_all[:, 49:52])).max(), ' d2e = door - eef:', np.abs(O_all[:, 7:10] - (O_all[:, 0:3] - O_all[:, 49:52])).max())
test = O_all[::997][:50]
t2 = cf_obs(test, np.tile([0.01, -0.02, 0.015], (50, 1)))
print('cf builder: eef displacement achieved', (t2[:, 49:52] - test[:, 49:52]).mean(0), 'max joint change', np.abs(t2[:, 14:21] - test[:, 14:21]).max())
print('zero-displacement leaves obs unchanged:', np.abs(cf_obs(test, np.zeros((50, 3))) - test).max())

# baseline placement field of the ORIGINAL policy along the lever, by phase
def sample_phase(mask, n=1500, seed=0):
    idx = np.argwhere(mask); rs = np.random.default_rng(seed)
    return idx[rs.choice(len(idx), min(n, len(idx)), replace=False)]
SV = np.array([-0.06, -0.045, -0.03, -0.015, 0.0, 0.015, 0.03, 0.045, 0.06])
print('\nORIGINAL policy: mean commanded hand velocity (mm/step) along lever dir / door normal / lever-up, vs hand displacement s along lever')
for pname, mask in phases.items():
    sel = sample_phase(mask); O = obs_tr[sel[:, 0], sel[:, 1]]
    l = LEV[sel[:, 0], sel[:, 1]]; nn = NRM[sel[:, 0], sel[:, 1]]; up = np.cross(l, nn)
    print(f' phase {pname}')
    for s in SV:
        tw, a = cart_cmd(W, cf_obs(O, s * l))
        print(f'   s={s*1000:6.1f} mm: v_lever {1000*(tw[:, :3]*l).sum(1).mean():7.2f}  v_normal {1000*(tw[:, :3]*nn).sum(1).mean():7.2f}  v_up {1000*(tw[:, :3]*up).sum(1).mean():7.2f}   a7 {a[:,7].mean():5.2f}')
```