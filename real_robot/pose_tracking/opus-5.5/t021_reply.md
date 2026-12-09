HYPOTHESIS: Near the goal the policy runs a lightly damped high-gain feedback loop through the observed arm motion. In training the reference generator's acceleration limit (8 rad/s² allows only about ±0.008 rad of motion at 5 Hz) filters it to a harmless ±0.01 rad dither. On the robot, `arm_ref_predict(0.2)` sent at 10 Hz bypasses that limiter (sent wr1 swings ±0.15 rad), so the same policy loop grows into a large 4–5 Hz limit cycle, mostly through wr1.

The frozen-arm test shows the oscillation is not purely internal. With the arm part of the observation frozen, feeding the policy's own outputs back through the action history converges within ~20 steps in all six cases. There is lightly damped ringing with a ~10-step period, the same period as the dither. So the limit cycle needs feedback through the measured arm state. Next I will measure, at hold-phase states from both environments, how strongly each action responds to each input group: q, qd, err5 and tip_vel in each history frame, and each action-history slot. I will use finite-difference forward passes and convert to physical units (rad of joint command per rad/s of joint velocity, etc.). The largest velocity- or error-derivative pathways into wr1 (and el0/el1/wr0) are the candidates for the edit. If wr1's own velocity inputs dominate, the fix can be very targeted.

```python
rng = np.random.default_rng(0)
def hold_states(D, es, nmax=40):
    S=[]
    for e in es:
        L=int(D['length'][e]); d,v=dist_speed(D,e)
        if not (d<0.05).any(): continue
        n0=int(np.argmax(d<0.05)); idx=np.arange(n0+10, L)
        if len(idx)==0: continue
        S.append(D['obs'][e, rng.choice(idx, size=min(nmax,len(idx)), replace=False)])
    return np.concatenate(S)
S_tr = hold_states(tr, [e for e in range(100) if tr['success'][e]], 10)
S_tg = hold_states(tg, range(20), 40)
print(S_tr.shape, S_tg.shape)
def jac(S, eps=1e-3):
    base = policy_forward(W, S)[-1]
    J = np.zeros((S.shape[0], 9, 240))
    for j in range(240):
        Sp = S.copy(); Sp[:, j] += eps
        J[:, :, j] = (policy_forward(W, Sp)[-1] - base)/eps
    return J
J_tr = jac(S_tr); J_tg = jac(S_tg)
Jm_tr = J_tr.mean(0); Jm_tg = J_tg.mean(0)
# group summary: for each arm action, sum over relevant inputs of own joint
for grp in ['arm_q_rel','arm_qd','err5','tip_vel']:
    for h in range(6):
        sl=F[f'hist{h}_{grp}']
        print(f'hist{h}_{grp:10s} TR', np.round(np.abs(Jm_tr[:6,sl]).sum(1),2), ' TG', np.round(np.abs(Jm_tg[:6,sl]).sum(1),2))
for i in range(10):
    sl=F[f'act_hist{i}']; print(f'act_hist{i} TR', np.round(np.abs(Jm_tr[:6,sl]).sum(1),2), ' TG', np.round(np.abs(Jm_tg[:6,sl]).sum(1),2))
```