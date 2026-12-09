HYPOTHESIS: the real actuation is an SDK trajectory follower that, every 0.1 s, re-plans a 0.2 s cubic from the arm's current state to the reference predicted 0.2 s ahead (with ~0.03–0.05 s latency); this look-ahead + re-planning amplifies the oscillatory part of the policy's commands and adds dead time, destabilizing the policy's near-goal feedback into the 4.6 Hz limit cycle

The surrogate confirms the qualitative mechanism (full model unstable, stable without prediction or without dead time), but a first-order lag toward the sampled sent command is too aggressive (surrogate speeds 3–6 m/s vs 0.3–0.8 real), so I need a plant model closer to the real follower. The step test fits a cubic (zero end velocity) spline over the trajectory duration plus ~0.03 s latency almost exactly (predicted t10/t50/t90 = 0.07/0.13/0.19 s vs measured 0.07/0.13/0.20 s for 0.2 s; 0.08/0.11 vs 0.08/0.11 for 0.1 s). I now implement this follower model (cubic re-planned at every command from the current state to the sent point, latency 2 steps) in the surrogate and check whether it reproduces the real limit cycle (frequency ~4.6 Hz, wr1 position std ≈ 0.06 rad, tip speed ≈ 0.3 m/s, distance ≈ 0.04 m), which would make it a usable predictor for weight edits.

```python
def rollout_surrogate3(Wts, obs0, q0_7, qd0_7, ref_init, goal_b, n_steps=400, hold_gate=True, vel_gain=0.9,
                       latency=2, pub_every=5, phase=0, predict_s=0.2, duration=0.2, body_pose=(0.006,0.002,0.519),
                       track_tau=0.0, record_obs=False, qd_noise=0.0, seed=0):
    """Policy + wrapper (filter, ref gen, hold gate) + SDK-follower model: every pub_every steps the ref predicted
    predict_s ahead is sent; after `latency` steps the follower re-plans a cubic from current (q,qd) to (sent,0) in `duration`."""
    rng = np.random.default_rng(seed)
    ref = wrap.ArmReferenceGenerator(LOW, UP, dt=0.02)
    ref.reset(ref_init['q']); ref.v = ref_init['v'].copy(); ref.desired = ref_init['desired'].copy(); ref.goal = np.clip(ref.desired, LOW, UP)
    hold = wrap.HoldGate(enabled=hold_gate, dt=0.02)
    obs = obs0.astype(np.float64).copy()
    q = q0_7.astype(np.float64).copy(); qd = qd0_7.astype(np.float64).copy()
    pending = []   # (activation_step, target)
    plan = None    # (t0, q_start, qd_start, target, D)
    dt=0.02
    dist_tr=[]; spd_tr=[]; act_tr=[]; q_tr=[]; held_tr=[]; obs_tr=[]; sent_tr=[]; ref_tr=[]
    for t in range(n_steps):
        if record_obs: obs_tr.append(obs.copy())
        out = policy_forward(Wts, obs[None].astype(np.float32))[-1][0]
        raw = np.clip(out, -3, 3)
        tip, Jc = FK(q); dist = float(np.linalg.norm(goal_b - tip))
        applied = hold.apply(raw.copy(), dist, float(np.max(np.abs(ref.v))), 0, True)
        a = np.clip(applied[:6], -1, 1)
        rq = ref.step(CENTER + a*HALF)
        if (t + phase) % pub_every == 0:
            sent = ref.predict(predict_s).copy() if predict_s > 0 else rq.copy()
            pending.append((t + latency, sent))
            sent_tr.append(sent)
        # activate pending commands
        while pending and pending[0][0] <= t:
            _, target = pending.pop(0)
            plan = (t, q[:6].copy(), qd[:6].copy(), target, duration)
        if plan is not None:
            t0, qs, vs, tgt, D = plan
            te = (t - t0 + 1)*dt   # time at end of this step since plan start
            if te >= D:
                q_new = tgt.copy(); qd_new = np.zeros(6)
            else:
                # cubic with q(0)=qs, q'(0)=vs, q(D)=tgt, q'(D)=0
                a0=qs; a1=vs; a2=(3*(tgt-qs) - 2*vs*D)/D**2; a3=(-2*(tgt-qs) + vs*D)/D**3
                q_new = a0 + a1*te + a2*te**2 + a3*te**3; qd_new = a1 + 2*a2*te + 3*a3*te**2
            if track_tau > 0:  # optional extra first-order tracking lag of the joints behind the planned trajectory
                q_new = q[:6] + (dt/track_tau)*(q_new - q[:6]); qd_new = (q_new - q[:6])/dt
        else:
            q_new = q[:6].copy(); qd_new = np.zeros(6)
        q[:6] = q_new; qd[:6] = qd_new*vel_gain + (rng.normal(0, qd_noise, 6) if qd_noise>0 else 0); qd[6] = 0.0
        tip, Jc = FK(q); tipv = Jc @ qd; err5 = 5*(goal_b - tip)
        frame = np.concatenate([q - DEFAULT7, qd, goal_b, err5, tipv])
        hist = obs[12:150].reshape(6,23); hist = np.concatenate([hist[1:], frame[None]],0)
        ah = obs[150:240].reshape(10,9); ah = np.concatenate([ah[1:], raw[None]],0)
        obs = np.concatenate([np.zeros(6), [0,0,-1.0], body_pose, hist.ravel(), ah.ravel()])
        dist_tr.append(np.linalg.norm(goal_b - tip)); spd_tr.append(np.linalg.norm(tipv)); act_tr.append(raw); q_tr.append(q.copy()); held_tr.append(hold.held); ref_tr.append(rq.copy())
    dist_tr=np.array(dist_tr); spd_tr=np.array(spd_tr); last=slice(n_steps-50,n_steps)
    succ = bool(np.all(dist_tr[last]<0.05) and np.all(spd_tr[last]<0.20))
    return dict(dist=dist_tr, spd=spd_tr, act=np.array(act_tr), q=np.array(q_tr), held=np.array(held_tr), success=succ,
                obs=np.array(obs_tr) if record_obs else None, sent=np.array(sent_tr), ref=np.array(ref_tr))

W = current_weights()
for e in [1,2,3,5]:
    o0,q0,qd0,ri,gb = target_init(e)
    for lat in [1,2,3]:
        r = rollout_surrogate3(W, o0,q0,qd0,ri,gb, latency=lat)
        f,P = periodogram(r['q'][150:,5]-r['q'][150:,5].mean(), fs=50)
        print(f"r{e} g{tg['goal_id'][e]} lat={lat}: {summarize(r)} | wr1 q std {r['q'][150:,5].std():.3f} ref std {r['ref'][150:,5].std():.3f} a5 std {r['act'][150:,5].std():.3f} peak f {f[np.argmax(P)]:.2f} Hz")
```