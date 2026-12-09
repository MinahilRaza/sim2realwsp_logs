HYPOTHESIS: the real arm follows the SENT command (the wrapper reference predicted 0.2 s ahead, updated only at 10 Hz) with a 0.04–0.06 s dead time and tau ≈ 0.07–0.10 s; the 0.2 s prediction amplifies the oscillatory part of the policy's reference (sent std ≈ 2x ref std) and together with the dead time and 10 Hz sampling destabilizes the policy's near-goal position/velocity feedback into a 4.6 Hz limit cycle

The multi-step identification clearly favours the sent-command-driven model (R² 0.98–0.99 vs 0.90–0.97 for a reference-driven lag) with dead time 2–3 steps and tau 0.07–0.10 s, matching the step-test latency; the sim arm is a tau 0.02 s, zero-dead-time tracker of the reference. I now put this plant into the surrogate (command every 5th step = ref.predict(0.2 s), first-order lag with dead time on the sent command) and run it from the recorded target initial states. Confirmation: the surrogate now produces a sustained oscillation of ~4–5 Hz with speeds of 0.2–0.8 m/s in the last second for goals 1–3, as in the real rollouts; I also check that removing the prediction or the dead time makes it settle, to see which ingredient matters.

```python
def rollout_surrogate2(Wts, obs0, q0_7, qd0_7, ref_init, goal_b, n_steps=400, hold_gate=True, vel_gain=0.9,
                       tau=np.array([0.07,0.07,0.07,0.07,0.10,0.10]), dead=np.array([3,3,3,3,2,2]), pub_every=5, phase=0,
                       predict_s=0.2, body_pose=(0.006,0.002,0.519), use_sent=True, seed=0, record_obs=False):
    ref = wrap.ArmReferenceGenerator(LOW, UP, dt=0.02)
    ref.reset(ref_init['q']); ref.v = ref_init['v'].copy(); ref.desired = ref_init['desired'].copy(); ref.goal = np.clip(ref.desired, LOW, UP)
    hold = wrap.HoldGate(enabled=hold_gate, dt=0.02)
    obs = obs0.astype(np.float64).copy()
    q = q0_7.astype(np.float64).copy(); qd = qd0_7.astype(np.float64).copy()
    maxd = int(dead.max())
    sent_hist = [q[:6].copy() for _ in range(maxd+1)]   # sent commands history (most recent last)
    sent = q[:6].copy()
    dist_tr=[]; spd_tr=[]; act_tr=[]; q_tr=[]; held_tr=[]; obs_tr=[]
    for t in range(n_steps):
        if record_obs: obs_tr.append(obs.copy())
        out = policy_forward(Wts, obs[None].astype(np.float32))[-1][0]
        raw = np.clip(out, -3, 3)
        tip, Jc = FK(q)
        dist = float(np.linalg.norm(goal_b - tip))
        applied = hold.apply(raw.copy(), dist, float(np.max(np.abs(ref.v))), 0, True)
        a = np.clip(applied[:6], -1, 1)
        rq = ref.step(CENTER + a*HALF)
        if use_sent:
            if (t + phase) % pub_every == 0:
                sent = ref.predict(predict_s).copy() if predict_s > 0 else rq.copy()
        else:
            sent = rq.copy()
        sent_hist.append(sent.copy()); sent_hist = sent_hist[-(maxd+1):]
        u = np.array([sent_hist[-1-int(dead[j])][j] for j in range(6)])
        q_new6 = q[:6] + (0.02/tau)*(u - q[:6])
        qd6 = (q_new6 - q[:6])/0.02 * vel_gain
        q[:6] = q_new6; qd[:6] = qd6; qd[6] = 0.0
        tip, Jc = FK(q); tipv = Jc @ qd; err5 = 5*(goal_b - tip)
        frame = np.concatenate([q - DEFAULT7, qd, goal_b, err5, tipv])
        hist = obs[12:150].reshape(6,23); hist = np.concatenate([hist[1:], frame[None]],0)
        ah = obs[150:240].reshape(10,9); ah = np.concatenate([ah[1:], raw[None]],0)
        obs = np.concatenate([np.zeros(6), [0,0,-1.0], body_pose, hist.ravel(), ah.ravel()])
        dist_tr.append(np.linalg.norm(goal_b - tip)); spd_tr.append(np.linalg.norm(tipv)); act_tr.append(raw); q_tr.append(q.copy()); held_tr.append(hold.held)
    dist_tr=np.array(dist_tr); spd_tr=np.array(spd_tr); last=slice(n_steps-50,n_steps)
    succ = bool(np.all(dist_tr[last]<0.05) and np.all(spd_tr[last]<0.20))
    return dict(dist=dist_tr, spd=spd_tr, act=np.array(act_tr), q=np.array(q_tr), held=np.array(held_tr), success=succ, obs=np.array(obs_tr) if record_obs else None)

def summarize(r):
    return f"succ={int(r['success'])} dmin={r['dist'].min():.3f} last d={r['dist'][-50:].mean():.3f}/{r['dist'][-50:].max():.3f} spd={r['spd'][-50:].mean():.2f}/{r['spd'][-50:].max():.2f} held={int(r['held'][-1])}"

W = current_weights()
for e in [1,2,3,5,6,7]:
    o0,q0,qd0,ri,gb = target_init(e)
    rA = rollout_surrogate2(W, o0,q0,qd0,ri,gb)                                   # full real-plant model
    rB = rollout_surrogate2(W, o0,q0,qd0,ri,gb, predict_s=0.0)                    # no prediction (send ref itself at 10 Hz)
    rC = rollout_surrogate2(W, o0,q0,qd0,ri,gb, dead=np.zeros(6,int))             # no dead time
    rD = rollout_surrogate2(W, o0,q0,qd0,ri,gb, use_sent=False, dead=np.zeros(6,int))  # ref-driven, no sampling
    print(f"r{e} g{tg['goal_id'][e]}\n  full: {summarize(rA)}\n  nopred: {summarize(rB)}\n  nodead: {summarize(rC)}\n  refdriven: {summarize(rD)}")
# oscillation frequency of full model for r1
o0,q0,qd0,ri,gb = target_init(1); rA = rollout_surrogate2(W, o0,q0,qd0,ri,gb)
f,P = periodogram(rA['q'][150:,5]-rA['q'][150:,5].mean(), fs=50); print("full model wr1 osc peak freq:", f[np.argmax(P)], "q std", rA['q'][150:,5].std().round(3), "act a5 std", rA['act'][150:,5].std().round(3))
```