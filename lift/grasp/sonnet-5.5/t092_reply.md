HYPOTHESIS: The target differs in the force the cube pushes back on the fingers and arm when the open fingers touch it during the descent; the policy reads the resulting joint_vel/joint_acc kick as a signal (for example "arrived, close now"), so it closes early and high, which makes bad grasps.

Run 90 backs this up with ep 6: train and target are identical until step 84, then at step 90 the target gripper command is already +0.64 at eef height gz = -1.4 cm, while train is still at -0.01 and only closes at gz = +0.2 cm. The finger fs is still near 80 mm there, so the closing at that moment is the policy's reaction to a contact disturbance (the open fingers touching a yawed and offset cube), not to geometry. Ep 15 shows the same pattern, and then the target fingers close on nothing (fs to 1 mm). Earlier tests also showed that the divergence enters through joint_vel/joint_acc. So I'll test a physically motivated input edit: shrink the weights on joint_vel and joint_acc toward their typical values. Two offline checks decide whether it is acceptable. First, fidelity: the edited policy's actions on the training observations should stay close to the original's. Second, invariance: on target versus matched training observations in the 30 steps after divergence, the edited policy's action difference should be smaller than the original's. If both hold, the edit addresses the cause. If invariance improves only when fidelity is badly damaged, the idea fails.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
F = OBS_FIELDS
W0orig = {k: load_original(k).copy() for k in NAMES}
SDv = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
MU = NORM['obs_mean']
# divergence windows (episode, t) from run 83's first_div
win_tr, win_tg = [], []
for e in range(20):
    if e == 15: continue
    d0 = first_div[e]
    for t in range(max(d0, 0), min(d0 + 30, 500)):
        win_tr.append(TR_O[e, t]); win_tg.append(TG_O[e, t])
win_tr = np.array(win_tr); win_tg = np.array(win_tg)
print("window samples", len(win_tr))
# fidelity set: train rollouts, steps 60..300, every 3rd step, all 100 eps
fid = TR_O[:, 60:300:3].reshape(-1, 60)
print("fidelity samples", len(fid))
# reference normalised values: mean over train steps 60..300
xnorm = lambda O: np.clip((O - MU) / SDv, -NORM['clip_obs'], NORM['clip_obs'])
x_ref = xnorm(TR_O[:, 60:300].reshape(-1, 60)).mean(0)
def shrink(W, cols, s):
    W2 = {k: v.copy() for k, v in W.items()}
    Wc = W['W0'][:, cols]
    W2['W0'][:, cols] = s * Wc
    W2['b0'] = W['b0'] + (1 - s) * (Wc @ x_ref[cols])
    return W2
def metrics(W2):
    a_fid_o = policy_act(W0orig, fid); a_fid_e = policy_act(W2, fid)
    fid_arm = np.abs(a_fid_e[:, :7] - a_fid_o[:, :7]).mean(); fid_a7 = np.abs(a_fid_e[:, 7] - a_fid_o[:, 7]).mean()
    ag, ar = policy_act(W2, win_tg), policy_act(W2, win_tr)
    inv_arm = np.abs(ag[:, :7] - ar[:, :7]).mean(); inv_a7 = np.abs(ag[:, 7] - ar[:, 7]).mean()
    return fid_arm, fid_a7, inv_arm, inv_a7
cv, ca = list(range(31, 38)), list(range(38, 45))
print("config                         fid_arm fid_a7 | inv_arm inv_a7")
print("original                      ", np.round(metrics(W0orig), 3))
for s in (0.75, 0.5, 0.25, 0.0):
    print(f"acc x{s}                    ", np.round(metrics(shrink(W0orig, ca, s)), 3))
for s in (0.75, 0.5, 0.25, 0.0):
    print(f"vel x{s}                    ", np.round(metrics(shrink(W0orig, cv, s)), 3))
for s in (0.5, 0.25):
    print(f"acc+vel x{s}                ", np.round(metrics(shrink(W0orig, cv + ca, s)), 3))
```