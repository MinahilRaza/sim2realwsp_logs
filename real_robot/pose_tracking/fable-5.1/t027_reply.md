HYPOTHESIS: the 4.6 Hz limit cycle is a velocity-feedback instability — the policy reads joint and fingertip velocities with a differentiator-like pattern across history frames (newest frame dominant, opposite sign on older frames; e.g. wr1: |gain| 0.094 at 4.6 Hz vs 0.039 at DC; el0 tip_vel_z: 0.195 vs 0.105) and a positive "lead" DC gain on joint velocity, which the stiff sim plant tolerated but the SDK follower's extra high-frequency phase lag turns regenerative

The Jacobians show the arm outputs respond to velocities mostly through the newest frame with sign-alternating older frames, i.e. a high-pass/differentiating readout whose gain at 4–5 Hz is 1–2.5x the DC gain; the structure is identical at training and target operating points, so the policy's learned high-frequency velocity response is simply too strong for the real plant. I now build a unified surrogate (sim plant: 0.04 s delay + reference generator + tau 0.02 tracking; real plant: 10 Hz predicted command + cubic follower, latency 1–2 steps) and test three principled edit families on W0 columns: A) scale all joint-velocity and tip-velocity input columns by α; B) replace each velocity channel's six per-frame weights by their mean (moving-average readout: keeps DC damping/lead, cuts high-frequency response); C) B followed by a mild α. Confirmation: candidate(s) that make the real-plant surrogate settle (speed <0.2 m/s, distance <0.05 m in the last second) for goals 1–3 while keeping the sim-plant surrogate's successes on training initial states.

```python
def make_ref(ref_init):
    ref = wrap.ArmReferenceGenerator(LOW, UP, dt=0.02)
    ref.reset(ref_init['q']); ref.v = ref_init['v'].copy(); ref.desired = ref_init['desired'].copy(); ref.goal = np.clip(ref.desired, LOW, UP)
    return ref

def run_loop(Wts, obs0, q0_7, qd0_7, ref_init, goal_b, plant='real', n_steps=400, hold_gate=True, latency=1, pub_every=5, phase=0,
             predict_s=0.2, duration=0.2, sim_delay=2, sim_tau=0.02, vel_gain=0.9, body_pose=(0.006,0.002,0.519), seed=0, obs_noise=0.0):
    rng = np.random.default_rng(seed)
    ref = make_ref(ref_init); hold = wrap.HoldGate(enabled=hold_gate, dt=0.02)
    obs = obs0.astype(np.float64).copy(); q = q0_7.astype(np.float64).copy(); qd = qd0_7.astype(np.float64).copy()
    pending=[]; plan=None; dt=0.02; des_hist=[ref.desired.copy() for _ in range(sim_delay+1)]
    dist_tr=[]; spd_tr=[]; act_tr=[]; q_tr=[]; held_tr=[]
    for t in range(n_steps):
        raw = np.clip(policy_forward(Wts, obs[None].astype(np.float32))[-1][0], -3, 3)
        tip, Jc = FK(q); dist = float(np.linalg.norm(goal_b - tip))
        applied = hold.apply(raw.copy(), dist, float(np.max(np.abs(ref.v))), 0, True)
        a = np.clip(applied[:6], -1, 1); arm_des = CENTER + a*HALF
        if plant == 'sim':
            ref.desired = 0.5*ref.desired + 0.5*arm_des; des_hist.append(ref.desired.copy()); des_hist = des_hist[-(sim_delay+1):]
            ref.goal = np.clip(des_hist[0], LOW, UP); ref.q, ref.v = ref._advance(ref.q, ref.v, ref.goal, dt)
            q_new = q[:6] + (dt/sim_tau)*(ref.q - q[:6]) if sim_tau > 0 else ref.q.copy()
            qd_new = (q_new - q[:6])/dt
        else:
            rq = ref.step(arm_des)
            if (t + phase) % pub_every == 0:
                pending.append((t + latency, ref.predict(predict_s).copy() if predict_s > 0 else rq.copy()))
            while pending and pending[0][0] <= t:
                _, target = pending.pop(0); plan = (t, q[:6].copy(), qd[:6].copy(), target, duration)
            if plan is not None:
                t0, qs, vs, tgt, D = plan; te = (t - t0 + 1)*dt
                if te >= D: q_new = tgt.copy(); qd_new = np.zeros(6)
                else:
                    a2=(3*(tgt-qs) - 2*vs*D)/D**2; a3=(-2*(tgt-qs) + vs*D)/D**3
                    q_new = qs + vs*te + a2*te**2 + a3*te**3; qd_new = vs + 2*a2*te + 3*a3*te**2
            else: q_new = q[:6].copy(); qd_new = np.zeros(6)
        q[:6] = q_new; qd[:6] = qd_new*vel_gain; qd[6] = 0.0
        tip, Jc = FK(q); tipv = Jc @ qd; err5 = 5*(goal_b - tip)
        qo = q - DEFAULT7; qdo = qd.copy()
        if obs_noise > 0: qo = qo + rng.uniform(-0.005,0.005,7); qdo = qdo + rng.uniform(-0.05,0.05,7)
        frame = np.concatenate([qo, qdo, goal_b, err5, tipv])
        hist = obs[12:150].reshape(6,23); hist = np.concatenate([hist[1:], frame[None]],0)
        ah = obs[150:240].reshape(10,9); ah = np.concatenate([ah[1:], raw[None]],0)
        obs = np.concatenate([np.zeros(6), [0,0,-1.0], body_pose, hist.ravel(), ah.ravel()])
        dist_tr.append(dist if False else np.linalg.norm(goal_b - tip)); spd_tr.append(np.linalg.norm(tipv)); act_tr.append(raw); q_tr.append(q.copy()); held_tr.append(hold.held)
    dist_tr=np.array(dist_tr); spd_tr=np.array(spd_tr); last=slice(n_steps-50,n_steps)
    succ = bool(np.all(dist_tr[last]<0.05) and np.all(spd_tr[last]<0.20))
    return dict(dist=dist_tr, spd=spd_tr, act=np.array(act_tr), q=np.array(q_tr), held=np.array(held_tr), success=succ)

def train_init(e):
    o0 = tr['obs'][e,0]; q0 = o0[OBS_FIELDS['hist5_arm_q_rel']].astype(np.float64) + DEFAULT7; qd0 = o0[OBS_FIELDS['hist5_arm_qd']].astype(np.float64)
    a0 = np.clip(tr['actions'][e,0,:6], -1, 1); des0 = CENTER + a0*HALF
    desired_prev = 2*tr['filtered_goal'][e,0] - des0
    ri = dict(q=tr['reference_q'][e,0] - tr['reference_qd'][e,0]*0.02, v=tr['reference_qd'][e,0].copy(), desired=desired_prev)
    return o0, q0, qd0, ri, o0[OBS_FIELDS['hist5_target_b']].astype(np.float64)

# sanity: sim plant on training initial states reproduces training outcomes?
W = current_weights()
agree=0; n=0
for e in range(0, 100, 4):
    o0,q0,qd0,ri,gb = train_init(e)
    r = run_loop(W, o0,q0,qd0,ri,gb, plant='sim')
    agree += int(r['success'] == bool(tr['success'][e])); n+=1
    if e < 16: print(f"train r{e}: real succ {tr['success'][e]} | sim-surrogate {summarize(r)} | real final d {np.linalg.norm(tr['obs'][e,399,OBS_FIELDS['hist5_err5']])/5:.3f}")
print(f"sim-surrogate agrees with recorded training success in {agree}/{n}")
```