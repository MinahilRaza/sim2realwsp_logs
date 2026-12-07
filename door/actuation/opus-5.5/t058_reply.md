HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency. During the turn, the force-limited joints (1 pushing the lever, 2 resisting drift) saturate and lose half their torque, while the lightly loaded joints (0, 5) still move at about 0.7 times training speed. The arm's posture therefore runs ahead of the handle angle, and the policy, which reads posture as turning progress, starts its pull phase (a1 toward 0) before the latch at about 1.13 rad.

The onset analysis confirms the posture-lead mechanism.

- **Lead separates outcomes.** At handle 0.9, posture leads the handle (measured along the training turning path, in handle-equivalent radians) by 0.00 in training, 0.13–0.21 (mean 0.17) in target successes and 0.20–0.33 (mean 0.25) in target failures.
- **Lead at onset.** When a1 starts dropping, at handle 1.02–1.13, the lead is 0.36–0.49 rad.
- **Restoring posture restores the push.** Swapping joint positions and eef_quat back to the matched training state returns a1 from about 0.6 to 0.81–1.0 in all 8 failing episodes.

This changes the picture for the gain fix. If joints 0 and 5 move with a mostly feedforward action during the turn, doubling their gain would make them run ahead faster and worsen the lead. If the policy instead corrects lead through those joints (negative feedback), restoring gain would help.

Next I compute directional derivatives of all actions along the lead direction at turn states in both environments: posture moved along the turning path with the handle fixed, with cos/sin updated exactly and end-effector pose via the fitted Jacobian. Negative derivatives on a0/a5 mean feedback, so gain is a cause-level fix. Near-zero or positive derivatives mean feedforward, so a fix should target how the policy reads progress instead.

```python
Jt = JK['turn']
def perturb_posture(o, dq):
    o = o.copy(); q = o[...,14:21] + dq
    o[...,14:21] = q; o[...,21:28] = np.cos(q); o[...,28:35] = np.sin(q)
    dp = Jt[0:3]@dq; o[...,49:52] += dp; o[...,10:13] -= dp; o[...,7:10] -= dp
    o[...,52:56] += Jt[3:7]@dq; o[...,56:60] += Jt[7:11]@dq
    return o
def dir_deriv(Wd, S, dq, eps=0.05):
    ap = np.clip(raw_act(Wd, perturb_posture(S, eps*dq)), -1, 1); am = np.clip(raw_act(Wd, perturb_posture(S, -eps*dq)), -1, 1)
    return (ap-am)/(2*eps)
pre_tg = np.concatenate([O_tg[e][(O_tg[e,:,13]>0.5)&(O_tg[e,:,13]<1.0)&(np.arange(500)<(ons.get(e,500) if e in fails else 500))] for e in range(20) if e!=9])
pre_tr = np.concatenate([O_tr[e][(O_tr[e,:,13]>0.5)&(O_tr[e,:,13]<1.0)] for e in range(100) if S_tr[e]])
np.set_printoptions(precision=2, suppress=True)
for name, S in [('train turn', pre_tr), ('target turn', pre_tg)]:
    D = dir_deriv(Wo, S, vpath)
    print(f'{name}: d a / d lead (per rad handle-equiv), median: {np.median(D,0)}   mean actions {np.clip(raw_act(Wo,S),-1,1).mean(0)}')
# per-joint posture perturbation: diagonal feedback d a_j / d q_j (median) in turn states
for name, S in [('train turn', pre_tr), ('target turn', pre_tg)]:
    diag = [np.median(dir_deriv(Wo, S, np.eye(7)[j])[:, j]) for j in range(7)]
    print(f'{name}: own-joint posture feedback d a_j/d q_j: {np.round(diag,1)}')
# how does lead change the hq-normalised speed: joint velocity of j0,j5 per step vs handle rate
for name,O,eps in [('train',O_tr,[e for e in range(100) if S_tr[e]]),('tg succ',O_tg,succ),('tg fail',O_tg,fails)]:
    v=[]; r=[]
    for e in eps:
        ta=first(O[e,:,13]>0.5); tb=first(O[e,:,13]>0.9)
        if ta>=0 and tb>ta: v.append((O[e,tb,14:21]-O[e,ta,14:21])/(tb-ta)); r.append((O[e,tb,13]-O[e,ta,13])/(tb-ta))
    print(f'{name:8s} joint speed (rad/step) hq .5->.9: {np.round(np.mean(v,0)*1e3,2)} e-3   handle rate {np.mean(r)*1e3:.2f}e-3')
```