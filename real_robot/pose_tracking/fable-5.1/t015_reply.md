HYPOTHESIS: the policy drives a 4.6 Hz limit cycle on the real robot; the gripper joint velocity channel (arm_qd[6]) is a strong candidate destabilizer — on the robot it jitters with std 0.2 rad/s (step-to-step 0.28) whereas in training it was essentially zero (±0.05 noise), so if the network is sensitive to it, it injects large action noise that the lagged arm turns into oscillation

The distribution comparison shows base velocities, gravity and body pose are quieter on the robot than in training (no problem there), but the gripper velocity f1x is an outlier: std 0.199 rad/s and step-to-step 0.28 on the robot vs 0.031/0.042 in training; the other arm_qd jitter is larger too but that is partly the oscillation itself. I now (1) check whether the f1x velocity jitter is present even when the arm is calm (e.g. target rollout 0, which never oscillated strongly), and (2) compute the network's finite-difference sensitivity of the 6 arm outputs to every input channel at recorded target observations, and multiply by each channel's step-to-step std in target vs training to rank which inputs inject action jitter. Confirmation: f1x velocity (or another noisy channel) has a large sensitivity × noise product in the target environment, far above training; refutation: the injected jitter is negligible, pointing back to plant dead time.

```python
W = current_weights()
def fwd(obs):
    return policy_forward(W, obs)[-1]
# (1) f1x velocity jitter in a calm rollout (target r0, goal 0) vs active ones
for e in [0,4,1,2]:
    L = tg['length'][e]; qd6 = tg['obs'][e,:L, OBS_FIELDS['hist5_arm_qd']][:,6]; q6 = tg['obs'][e,:L, OBS_FIELDS['hist5_arm_q_rel']][:,6]
    tipspd = np.linalg.norm(tg['obs'][e,:L, OBS_FIELDS['hist5_tip_vel']],axis=1)
    print(f"target r{e}: f1x q mean {q6.mean():.4f} std {q6.std():.4f}; f1x qd std {qd6.std():.3f} step-diff {np.diff(qd6).std():.3f}; mean tip speed {tipspd.mean():.2f}; corr(|qd6|, tipspd)={np.corrcoef(np.abs(qd6),tipspd)[0,1]:.2f}")
    print("   f1x qd sample:", np.round(qd6[200:215],3))
# (2) finite-difference sensitivity at target observations near goal (steps 150+ of rollouts with goal 1-3)
rng = np.random.default_rng(0)
obs_near = np.concatenate([tg['obs'][e,150:tg['length'][e]] for e in [1,2,5,6,9,10,13,14,17,18]])
sel = obs_near[rng.choice(len(obs_near), 300, replace=False)]
base = fwd(sel)
eps = 1e-3
S = np.zeros((240, 6))
for i in range(240):
    p = sel.copy(); p[:,i] += eps
    S[i] = ((fwd(p) - base)[:, :6] / eps).mean(0)   # mean sensitivity (sign-aware)
Sabs = np.zeros((240,6))
for i in range(240):
    p = sel.copy(); p[:,i] += eps
    Sabs[i] = np.abs((fwd(p) - base)[:, :6] / eps).mean(0)
# per-channel step-to-step std in target and training
def stack_diff_all(data):
    return np.concatenate([np.diff(data['obs'][e,:data['length'][e]],axis=0) for e in range(len(data['length']))])
dT = stack_diff_all(tg).std(0); dR = stack_diff_all(tr).std(0)
inj_T = Sabs.sum(1) * dT; inj_R = Sabs.sum(1) * dR
names = [None]*240
for k,v in OBS_FIELDS.items():
    for i in range(v.start, v.stop): names[i] = f"{k}[{i-v.start}]"
order = np.argsort(-inj_T)[:25]
print("\nTop channels by |sensitivity|*target step-std (sum over 6 arm outputs):")
for i in order:
    print(f"{names[i]:22s} sens {Sabs[i].sum():.3f}  tgt step-std {dT[i]:.3f} inj_T {inj_T[i]:.4f} | trn step-std {dR[i]:.3f} inj_R {inj_R[i]:.4f}")
print("total inj target %.3f, training %.3f" % (inj_T.sum(), inj_R.sum()))
```