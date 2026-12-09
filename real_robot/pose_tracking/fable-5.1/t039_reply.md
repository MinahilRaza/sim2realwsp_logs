HYPOTHESIS: cause (1) velocity-feedback instability, fixed by low-passing the velocity readout (edit B); cause (2) weak static error feedback near the goal (err5 ×1.5 at the final observations moves the fingertip only ~0.5 cm toward the goal per step; for goal 0 the error response is routed into the saturated wrist roll), leaving 3–7 cm offsets — a limitation the policy already had in the sim with the body frozen

The counterfactuals show err5 scaling helps modestly for goals 1–3 and the random goals (static shift toward the goal ∝ k, ≈ 1 cm at k=2) but not for goal 0, whose error response goes to wr1 which is clipped at its joint limit; so goal 0 is unlikely to be rescued by moderate re-weighting, while the main win is restoring stability for all other goals. To test the candidates on many situations within the time budget, I now implement a batched surrogate (vectorized FK, per-rollout reference generators and hold gates) and time it; then I will evaluate the candidates (A0.25, B, C0.5, with and without err5 ×1.3/1.5) on all 20 target initial states and 100 training initial states under the real-plant model with several latencies, and under the sim control. Confirmation at this step: the batched surrogate matches the single-rollout version on a few cases and runs ≥ 100 rollouts within ~1 minute.

```python
def fk_batch(q7):  # q7: (N,7) -> tip (N,3), J (N,3,7)
    N = q7.shape[0]
    R = np.tile(np.eye(3), (N,1,1)); p = np.zeros((N,3)); jp=[]; ja=[]
    origins = wrap.ARM_FK_JOINT_ORIGINS; axes = wrap.ARM_FK_AXIS_INDICES
    for i, ax in enumerate(axes):
        p = p + np.einsum('nij,j->ni', R, origins[i]); jp.append(p.copy()); ja.append(R[:,:,ax].copy())
        c = np.cos(q7[:,i]); s = np.sin(q7[:,i]); Rot = np.zeros((N,3,3))
        if ax == 0: Rot[:,0,0]=1; Rot[:,1,1]=c; Rot[:,1,2]=-s; Rot[:,2,1]=s; Rot[:,2,2]=c
        elif ax == 1: Rot[:,0,0]=c; Rot[:,0,2]=s; Rot[:,1,1]=1; Rot[:,2,0]=-s; Rot[:,2,2]=c
        else: Rot[:,0,0]=c; Rot[:,0,1]=-s; Rot[:,1,0]=s; Rot[:,1,1]=c; Rot[:,2,2]=1
        R = np.einsum('nij,njk->nik', R, Rot)
    p = p + np.einsum('nij,j->ni', R, wrap.ARM_FK_TIP_OFFSET)
    Jb = np.zeros((N,3,7))
    for i in range(7): Jb[:,:,i] = np.cross(ja[i], p - jp[i])
    return p, Jb
# check vs wrapper FK
qtest = np.array([target_init(e)[1] for e in range(5)]); pb, Jb = fk_batch(qtest)
print("batched FK max diff:", max(np.abs(pb[i]-FK(qtest[i])[0]).max() for i in range(5)), max(np.abs(Jb[i]-FK(qtest[i])[1]).max() for i in range(5)))

def run_batch(Wts, inits, plant='real', n_steps=400, hold_gate=True, latency=1, pub_every=5, phase=0, predict_s=0.2, duration=0.2,
              sim_delay=2, wn=WN, zeta=ZETA, vel_gain=0.9, body_pose=(0.006,0.002,0.519), obs_noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    N = len(inits); dt=0.02; sub=10; h=dt/sub
    refs = [make_ref(ri) for (_,_,_,ri,_) in inits]; holds=[wrap.HoldGate(enabled=hold_gate, dt=dt) for _ in range(N)]
    obs = np.stack([o0 for (o0,_,_,_,_) in inits]).astype(np.float64); q = np.stack([q0 for (_,q0,_,_,_) in inits]).astype(np.float64)
    qd = np.stack([qd0 for (_,_,qd0,_,_) in inits]).astype(np.float64); goal = np.stack([gb for (_,_,_,_,gb) in inits]).astype(np.float64)
    des_hist = [np.stack([r.desired for r in refs]) for _ in range(sim_delay+1)]
    pend_t = []; pend_tgt = []   # queue of (activation step, targets (N,6))
    plan_t0 = np.full(N, -1); plan_qs = q[:,:6].copy(); plan_vs = qd[:,:6].copy(); plan_tgt = q[:,:6].copy()
    dist_tr = np.zeros((n_steps,N)); spd_tr=np.zeros((n_steps,N)); act_tr=np.zeros((n_steps,N,9)); held_tr=np.zeros((n_steps,N),bool)
    for t in range(n_steps):
        raw = np.clip(policy_forward(Wts, obs.astype(np.float32))[-1], -3, 3).astype(np.float64)
        tip, Jb = fk_batch(q); dist = np.linalg.norm(goal - tip, axis=1)
        applied = np.stack([holds[i].apply(raw[i].copy(), float(dist[i]), float(np.max(np.abs(refs[i].v))), 0, True) for i in range(N)])
        a = np.clip(applied[:,:6], -1, 1); arm_des = CENTER + a*HALF
        if plant == 'sim':
            for i,r in enumerate(refs): r.desired = 0.5*r.desired + 0.5*arm_des[i]
            des_hist.append(np.stack([r.desired for r in refs])); des_hist = des_hist[-(sim_delay+1):]
            goals_ = np.clip(des_hist[0], LOW, UP); qq = q[:,:6].copy(); vv = qd[:,:6].copy()
            for s in range(sub):
                rqs = []
                for i,r in enumerate(refs):
                    r.goal = goals_[i]; r.q, r.v = r._advance(r.q, r.v, r.goal, h); rqs.append(r.q)
                rqs = np.stack(rqs); acc = wn*wn*(rqs-qq) - 2*zeta*wn*vv; vv = vv + acc*h; qq = qq + vv*h
            q_new, qd_new, vg = qq, vv, 1.0
        else:
            rq = np.stack([refs[i].step(arm_des[i]) for i in range(N)])
            if (t+phase) % pub_every == 0:
                sent = np.stack([refs[i].predict(predict_s) for i in range(N)]) if predict_s>0 else rq.copy()
                pend_t.append(t+latency); pend_tgt.append(sent)
            while pend_t and pend_t[0] <= t:
                pend_t.pop(0); tgt = pend_tgt.pop(0); plan_t0[:] = t; plan_qs = q[:,:6].copy(); plan_vs = qd[:,:6].copy(); plan_tgt = tgt
            te = (t - plan_t0 + 1)*dt; active = plan_t0 >= 0
            D = duration; a2 = (3*(plan_tgt-plan_qs) - 2*plan_vs*D)/D**2; a3 = (-2*(plan_tgt-plan_qs) + plan_vs*D)/D**3
            tee = te[:,None]
            q_cub = plan_qs + plan_vs*tee + a2*tee**2 + a3*tee**3; v_cub = plan_vs + 2*a2*tee + 3*a3*tee**2
            done = (te >= D)[:,None]
            q_new = np.where(done, plan_tgt, q_cub); qd_new = np.where(done, 0.0, v_cub)
            q_new = np.where(active[:,None], q_new, q[:,:6]); qd_new = np.where(active[:,None], qd_new, 0.0); vg = vel_gain
        q[:,:6] = q_new; qd[:,:6] = qd_new*vg; qd[:,6] = 0.0
        tip, Jb = fk_batch(q); tipv = np.einsum('nij,nj->ni', Jb, qd); err5 = 5*(goal - tip)
        qo = q - DEFAULT7; qdo = qd.copy()
        if obs_noise>0: qo = qo + rng.uniform(-0.005,0.005,qo.shape); qdo = qdo + rng.uniform(-0.05,0.05,qdo.shape)
        frame = np.concatenate([qo, qdo, goal, err5, tipv], axis=1)
        hist = obs[:,12:150].reshape(N,6,23); hist = np.concatenate([hist[:,1:], frame[:,None]],1)
        ah = obs[:,150:240].reshape(N,10,9); ah = np.concatenate([ah[:,1:], raw[:,None]],1)
        obs = np.concatenate([np.zeros((N,6)), np.tile([0,0,-1.0],(N,1)), np.tile(body_pose,(N,1)), hist.reshape(N,-1), ah.reshape(N,-1)],1)
        dist_tr[t] = np.linalg.norm(goal-tip,axis=1); spd_tr[t] = np.linalg.norm(tipv,axis=1); act_tr[t]=raw; held_tr[t] = [hd.held for hd in holds]
    last = slice(n_steps-50, n_steps)
    succ = np.all(dist_tr[last]<0.05,0) & np.all(spd_tr[last]<0.20,0)
    return dict(dist=dist_tr, spd=spd_tr, act=act_tr, held=held_tr, success=succ)
import time
inits = [target_init(e) for e in [1,2,3]]
t0=time.time(); rb = run_batch(W, inits, plant='real', latency=1); print("batch time for 3 rollouts: %.1fs" % (time.time()-t0))
for i,e in enumerate([1,2,3]):
    r = run_loop2(W, *target_init(e), plant='real', latency=1)
    print(f"r{e}: single final d {r['dist'][-50:].mean():.3f} spd {r['spd'][-50:].mean():.2f} | batch final d {rb['dist'][-50:,i].mean():.3f} spd {rb['spd'][-50:,i].mean():.2f}")
inits100 = [train_init(e) for e in range(100)]
t0=time.time(); rb = run_batch(W, inits100[:50], plant='real', latency=1); print("batch time for 50 rollouts: %.1fs" % (time.time()-t0), " succ", rb['success'].sum())
```