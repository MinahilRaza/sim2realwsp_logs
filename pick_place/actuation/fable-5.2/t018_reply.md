HYPOTHESIS: The target environment makes the arm about 0.71x as fast and delays every action by two control steps; the policy's gripper set point depends on the arm speed it reads, and its relay-type feedback loops (finger opening, joint velocity) cannot tolerate the dead time, so the fingers swing widely and close at the wrong moment.

The observation conventions are now pinned down: the site quaternion is the hand quaternion composed with a fixed -90 degree rotation about z and stored with non-negative w, and the carton-relative quaternion is the hand rotation inverse times the carton rotation with the same one-step lag as the relative position. With these and the kinematic polynomial I can recompute every arm-dependent input for a displaced arm. I will now write that function, with two variants for the carton (static in the world, or moving rigidly with the hand as when grasped), and validate it against the recordings: advancing a recorded observation by the actual joint displacement over the next two steps should reproduce the recorded observation two steps later in all arm-dependent fields. If the reconstruction error is at the millimetre level, I can use it to compute what the policy would output for an anticipated state, which is the reference any first-layer anticipation edit has to reproduce.

```python
Rz_m90 = Rot.from_quat([0, 0, -np.sqrt(0.5), np.sqrt(0.5)])
def fk_eval(q):
    out = fk.predict(pf4.transform(kin_feats(q.astype(np.float64))))
    return out[:, :3], out[:, 3:7]

def advance_obs(obs, dq, carton='static', dgrip=None):
    """recompute all arm-dependent inputs for joint displacement dq (N,7). carton: 'static' or 'held'."""
    o = obs.astype(np.float64).copy()
    q0 = o[:, JP]; q1 = q0 + dq
    p0, e0 = fk_eval(q0); p1, e1 = fk_eval(q1)
    eef_old = o[:, EP].copy(); quat_old = o[:, EQ].copy()
    eef_new = eef_old + (p1 - p0)
    quat_new = quat_old + (e1 - e0); quat_new /= np.linalg.norm(quat_new, axis=1, keepdims=True)
    R_old = Rot.from_quat(quat_old); R_new = Rot.from_quat(quat_new)
    o[:, JP] = q1; o[:, OBS_FIELDS['joint_pos_cos']] = np.cos(q1); o[:, OBS_FIELDS['joint_pos_sin']] = np.sin(q1)
    o[:, EP] = eef_new; o[:, EQ] = quat_new
    o[:, EQS] = canon((R_new * Rz_m90).as_quat())
    milk = o[:, MP].copy()
    if carton == 'static':
        rel_old = R_old.inv().apply(milk - eef_old); rel_new = R_new.inv().apply(milk - eef_new)
        o[:, M2E] = o[:, M2E] + (rel_new - rel_old)
        m2q_old = Rot.from_quat(np.where(np.abs(o[:, M2Q]).sum(1, keepdims=True) < 1e-9, np.array([[0, 0, 0, 1.0]]), o[:, M2Q]))
        o[:, M2Q] = np.where(np.abs(obs[:, M2Q]).sum(1, keepdims=True) < 1e-9, 0.0, canon(((R_new.inv() * R_old) * m2q_old).as_quat()))
    elif carton == 'held':
        Rd = R_new * R_old.inv()
        o[:, MP] = eef_new + Rd.apply(milk - eef_old)
        o[:, MQ] = (Rd * Rot.from_quat(o[:, MQ])).as_quat()
        # keep sign convention of milk_quat continuous with the old one
        sgn = np.sign((o[:, MQ] * obs[:, MQ]).sum(1, keepdims=True)); sgn[sgn == 0] = 1
        o[:, MQ] *= sgn
    if dgrip is not None:
        o[:, 60] += dgrip[:, 0]; o[:, 61] += dgrip[:, 1]
    return o.astype(np.float32)

# validation: advance obs[t] by the actual dq over h steps and compare with obs[t+h]
def validate(obs_all, phases, h, name):
    E_, T_ = obs_all.shape[:2]
    ts = np.arange(5, 495 - h)
    A = obs_all[:, ts].reshape(-1, 64); B = obs_all[:, ts + h].reshape(-1, 64)
    grasp = phases[:, ts, 1].reshape(-1) & phases[:, ts + h, 1].reshape(-1)
    nog = ~phases[:, ts, 1].reshape(-1) & ~phases[:, ts + h, 1].reshape(-1)
    still = np.linalg.norm(B[:, MP] - A[:, MP], axis=1) < 1e-4
    dq = (B[:, JP] - A[:, JP]).astype(np.float64)
    for label, mask, mode in (('carton static (no contact, carton not moving)', nog & still, 'static'), ('carton held (grasp)', grasp, 'held')):
        adv = advance_obs(A[mask], dq[mask], carton=mode)
        print(f'{name} h={h}, {label}: n={mask.sum()}')
        for k in ('milk_to_eef_pos', 'milk_to_eef_quat', 'milk_pos', 'milk_quat', 'eef_pos', 'eef_quat', 'eef_quat_site'):
            s = OBS_FIELDS[k]
            base = np.sqrt(((B[mask][:, s] - A[mask][:, s]) ** 2).mean()); err = np.sqrt(((B[mask][:, s] - adv[:, s]) ** 2).mean())
            print(f'    {k:18s} rms change {base:.5f}  rms error after advance {err:.5f}')
validate(obs_tg, tg['phases'], 2, 'TARGET')
validate(obs_tr[:30], tr['phases'][:30], 2, 'TRAIN')
```