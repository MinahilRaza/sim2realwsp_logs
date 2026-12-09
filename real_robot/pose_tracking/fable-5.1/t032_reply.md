HYPOTHESIS: the policy's velocity-feedback loop has a small stability margin; the sim plant (2-step delay + reference generator + second-order PD joints) kept it stable, while the robot's SDK follower (10 Hz re-planned 0.2 s cubics toward the 0.2-s-ahead reference, ~0.02–0.04 s latency) adds high-frequency lag/amplification that turns it into the 4.6 Hz limit cycle

The second-order joint model fits the training data well for the distal joints (velocity R² ≥ 0.99 for el1/wr0/wr1), less for sh1/el0 but with position R² > 0.99. I now rebuild the sim control with this per-joint second-order tracking (2 ms substeps, 2-step filtered-goal delay) and check agreement with the recorded training outcomes and final speeds; if it agrees, I will use "sim control" (should stay successful) and "real plant" (should become stable) as the two test beds for edits. Confirmation: ≥ 20/25 agreement and recorded-like calm final speeds (~0.03 m/s).

```python
WN = np.array([best2[j][1] for j in range(6)], float); ZETA = np.array([best2[j][2] for j in range(6)], float)
def run_loop2(Wts, obs0, q0_7, qd0_7, ref_init, goal_b, plant='real', n_steps=400, hold_gate=True, latency=1, pub_every=5, phase=0,
              predict_s=0.2, duration=0.2, sim_delay=2, wn=WN, zeta=ZETA, vel_gain=0.9, body_pose=(0.006,0.002,0.519), seed=0, obs_noise=0.0,
              follower_tau=0.0):
    rng = np.random.default_rng(seed)
    ref = make_ref(ref_init); hold = wrap.HoldGate(enabled=hold_gate, dt=0.02)
    obs = obs0.astype(np.float64).copy(); q = q0_7.astype(np.float64).copy(); qd = qd0_7.astype(np.float64).copy()
    pending=[]; plan=None; dt=0.02; sub=10; h=dt/sub; des_hist=[ref.desired.copy() for _ in range(sim_delay+1)]
    prev_ref = ref.q.copy()
    dist_tr=[]; spd_tr=[]; act_tr=[]; q_tr=[]; held_tr=[]
    for t in range(n_steps):
        raw = np.clip(policy_forward(Wts, obs[None].astype(np.float32))[-1][0], -3, 3)
        tip, Jc = FK(q); dist = float(np.linalg.norm(goal_b - tip))
        applied = hold.apply(raw.copy(), dist, float(np.max(np.abs(ref.v))), 0, True)
        a = np.clip(applied[:6], -1, 1); arm_des = CENTER + a*HALF
        if plant == 'sim':
            ref.desired = 0.5*ref.desired + 0.5*arm_des; des_hist.append(ref.desired.copy()); des_hist = des_hist[-(sim_delay+1):]
            ref.goal = np.clip(des_hist[0], LOW, UP)
            qq = q[:6].copy(); vv = qd[:6].copy()
            for s in range(sub):   # ref gen advanced per substep, PD joints integrate
                ref.q, ref.v = ref._advance(ref.q, ref.v, ref.goal, h)
                acc = wn*wn*(ref.q - qq) - 2*zeta*wn*vv; vv = vv + acc*h; qq = qq + vv*h
            q_new, qd_new = qq, vv; vg = 1.0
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
            vg = vel_gain
        q[:6] = q_new; qd[:6] = qd_new*vg; qd[6] = 0.0
        tip, Jc = FK(q); tipv = Jc @ qd; err5 = 5*(goal_b - tip)
        qo = q - DEFAULT7; qdo = qd.copy()
        if obs_noise > 0: qo = qo + rng.uniform(-0.005,0.005,7); qdo = qdo + rng.uniform(-0.05,0.05,7)
        frame = np.concatenate([qo, qdo, goal_b, err5, tipv])
        hist = obs[12:150].reshape(6,23); hist = np.concatenate([hist[1:], frame[None]],0)
        ah = obs[150:240].reshape(10,9); ah = np.concatenate([ah[1:], raw[None]],0)
        obs = np.concatenate([np.zeros(6), [0,0,-1.0], body_pose, hist.ravel(), ah.ravel()])
        dist_tr.append(np.linalg.norm(goal_b - tip)); spd_tr.append(np.linalg.norm(tipv)); act_tr.append(raw); q_tr.append(q.copy()); held_tr.append(hold.held)
    dist_tr=np.array(dist_tr); spd_tr=np.array(spd_tr); last=slice(n_steps-50,n_steps)
    succ = bool(np.all(dist_tr[last]<0.05) and np.all(spd_tr[last]<0.20))
    return dict(dist=dist_tr, spd=spd_tr, act=np.array(act_tr), q=np.array(q_tr), held=np.array(held_tr), success=succ)

W = current_weights()
agree=0; sp=[]; n=0
for e in range(0,100,4):
    o0,q0,qd0,ri,gb = train_init(e)
    r = run_loop2(W, o0,q0,qd0,ri,gb, plant='sim')
    agree += int(r['success']==bool(tr['success'][e])); sp.append(r['spd'][-50:].mean()); n+=1
    if e in (0,4,16,24): print(f"train r{e} rec succ {tr['success'][e]} | {summarize(r)}")
print(f"sim control (2nd-order joints, 2-step delay): agree {agree}/{n}, mean final speed {np.mean(sp):.3f}")
# and with observation noise as in training
agree=0; sp=[]
for e in range(0,100,4):
    o0,q0,qd0,ri,gb = train_init(e)
    r = run_loop2(W, o0,q0,qd0,ri,gb, plant='sim', obs_noise=1.0)
    agree += int(r['success']==bool(tr['success'][e])); sp.append(r['spd'][-50:].mean())
print(f"with obs noise: agree {agree}/{n}, mean final speed {np.mean(sp):.3f}")
```