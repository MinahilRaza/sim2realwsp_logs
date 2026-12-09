HYPOTHESIS: the real actuation is an SDK follower re-planning 0.2 s cubics toward the 0.2-s-ahead predicted reference at 10 Hz with ~0.02–0.04 s latency; this amplifies and delays the policy's near-goal corrections and destabilizes its feedback into the 4.6 Hz limit cycle; the closed-loop surrogate overestimates the cycle amplitude, so some element of my loop replica still differs from the robot

The open-loop validation is good: driven by the recorded sent commands, the cubic follower with 1-step latency reproduces the measured joints with R² 0.975–0.997 and an oscillation amplitude ratio of 0.8–1.1 — the plant model is faithful. So the excess instability of the closed-loop surrogate must come from the loop replica (network evaluation, observation assembly, timing) rather than the plant. I now (1) verify that `policy_forward` reproduces the recorded actions on the recorded observations in both environments, and (2) run the surrogate from a target rollout's start and compare it step by step with the real rollout (distance, joints, actions) to find the first point of divergence. Confirmation: forward pass matches to ~1e-5 and the surrogate tracks the real rollout for the first ~1 s before diverging; a mismatch in (1) would point to an observation/ordering problem.

```python
W = current_weights()
for name, data in [('target', tg), ('train', tr)]:
    errs=[]
    for e in range(len(data['length'])):
        L = data['length'][e]
        pred = np.clip(policy_forward(W, data['obs'][e,:L].astype(np.float32))[-1], -3, 3)
        errs.append(np.abs(pred - data['actions'][e,:L]).max())
    print(name, "max |policy_forward - recorded action| over rollouts:", np.max(errs), " median:", np.median(errs))
# also compare with the raw (unclipped) onnx outputs in the log
d=logs[1]; L=tg['length'][1]
raw_log = np.stack([d[f'onnx.session.out.actions[{j}]'][:L] for j in range(9)],1)
pred = policy_forward(W, tg['obs'][1,:L].astype(np.float32))[-1]
print("vs onnx raw output max diff:", np.nanmax(np.abs(pred-raw_log)))
# step-by-step comparison surrogate vs real for r1, first 60 steps
e=1; o0,q0,qd0,ri,gb = target_init(e)
r = rollout_surrogate3(W, o0,q0,qd0,ri,gb, latency=1, n_steps=120, record_obs=True)
dreal = d['dist_tip_goal'][:L]; qreal = np.stack([d[f'arm_q[{j}]'][:L] for j in range(7)],1)
print("step | real dist, sur dist | real wr1 q, sur wr1 q | real a5, sur a5 | real el1 q, sur el1 q")
for t in [0,2,5,10,15,20,30,40,50,60,80,100,119]:
    print(f"{t:4d} | {dreal[t+1]:.3f} {r['dist'][t]:.3f} | {qreal[t+1,5]:+.3f} {r['q'][t,5]:+.3f} | {tg['actions'][e,t,5]:+.3f} {r['act'][t,5]:+.3f} | {qreal[t+1,3]:+.3f} {r['q'][t,3]:+.3f}")
# obs mismatch at step 1,2 (surrogate obs[t] vs real obs[t])
for t in [1,2,5]:
    diff = r['obs'][t]-tg['obs'][e,t]
    idx = np.argsort(-np.abs(diff))[:6]
    print(f"obs diff step {t}: ", [(names_i:= [k for k,v in OBS_FIELDS.items() if v.start<=i<v.stop][0]+f"[{i-OBS_FIELDS[[k for k,v in OBS_FIELDS.items() if v.start<=i<v.stop][0]].start}]", round(float(diff[i]),4)) for i in idx])
```