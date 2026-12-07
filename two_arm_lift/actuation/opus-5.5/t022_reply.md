HYPOTHESIS: robot0's joint damping is halved in the target environment. The policy's commands play out with less damping, and in addition the policy reads joint velocities and joint accelerations that are inflated relative to training. Both degrade its feedback during reach and grasp.

Recomputing robot0's observation from the joint angles reproduces the recorded fields to 4.5e-4, so the kinematic observation model is valid. The policy depends strongly on joint_acc as well as joint_vel: a 1-std perturbation changes robot0's arm actions by 0.12 and 0.18 on average. So the acceleration channel must be part of the closed-loop model. The ideal compensation (training-equivalent torque) would also restore training-like accelerations. Now I will compute the linearised closed loop of robot0 in free motion at recorded states: policy Jacobians with respect to q, v and acc, plus the identified per-joint plant for kd = 14.14 or 7.07, with acc modelled as kp·(goal − q) − kd·v. I will report the spectral radius of the one-step map for the original policy under training and target plants. Spectral radii clearly closer to (or above) 1 under the target plant would confirm that the halved damping erodes the loop's stability. This is the baseline against which I will then compare fixes.

```python
def jac_robot0(Wx, obs_list, eps=1e-4):
    N = len(obs_list); base_pre = preclip(Wx, np.array(obs_list))[:, 0:7]
    Jq = np.zeros((N,7,7)); Jv = np.zeros((N,7,7)); Ja = np.zeros((N,7,7))
    for j in range(7):
        Oq = np.array([recompute_robot0(o_.astype(float), o_[19:26].astype(float)+eps*np.eye(7)[j], o_[40:47].astype(float), o_[47:54].astype(float)) for o_ in obs_list])
        Jq[:,:,j] = (preclip(Wx, Oq)[:,0:7]-base_pre)/eps
        Ov = np.array(obs_list, dtype=float); Ov[:,40+j] += eps; Jv[:,:,j] = (preclip(Wx, Ov)[:,0:7]-base_pre)/eps
        Oa = np.array(obs_list, dtype=float); Oa[:,47+j] += eps*10; Ja[:,:,j] = (preclip(Wx, Oa)[:,0:7]-base_pre)/(eps*10)
    sat = np.abs(base_pre) > 1
    for Jx in (Jq, Jv, Ja): Jx[sat] = 0.0
    return Jq, Jv, Ja, base_pre
def closed_loop(Jq, Jv, Ja, kd, kp=50.0):
    al, be, ga, de = coeffs(kp, kd); I = np.eye(7); N = len(Jq); rho = np.zeros(N)
    for n in range(N):
        Ka = np.hstack([Jq[n] - kp*Ja[n], Jv[n] - kd*Ja[n], kp*Ja[n]])  # a = Ka [q, v, g]
        Sq = np.hstack([I, np.zeros((7,14))]); Sv = np.hstack([np.zeros((7,7)), I, np.zeros((7,7))])
        Qn = Sq + 0.05*al*Ka + be*Sv
        Vn = 0.05*ga*Ka + de*Sv
        Gn = Sq + 0.05*Ka
        M = np.vstack([Qn, Vn, Gn]); rho[n] = np.max(np.abs(np.linalg.eigvals(M)))
    return rho
# free-motion approach states from training (robot0 not grasping, no lift, step 5-80)
rng = np.random.default_rng(2)
sel = [(e,t) for e in range(100) for t in range(5,80) if not tr['phases'][e,t,2] and not tr['phases'][e,t,4]]
sel = [sel[i] for i in rng.choice(len(sel), 600, replace=False)]
OBS_free_tr = [tr['obs'][e,t] for e,t in sel]
selg = [(e,t) for e in range(20) for t in range(5,80) if not tg['phases'][e,t,2] and not tg['phases'][e,t,4]]
selg = [selg[i] for i in rng.choice(len(selg), 400, replace=False)]
OBS_free_tg = [tg['obs'][e,t] for e,t in selg]
Jo_tr = jac_robot0(W, OBS_free_tr); Jo_tg = jac_robot0(W, OBS_free_tg)
for lab_, Jx in [('train states', Jo_tr), ('target states', Jo_tg)]:
    r_tr = closed_loop(*Jx[:3], kd=14.14); r_tg = closed_loop(*Jx[:3], kd=7.07)
    print(lab_, 'orig policy: rho train-plant median %.3f p90 %.3f frac>1 %.3f | target-plant median %.3f p90 %.3f frac>1 %.3f' % (np.median(r_tr), np.percentile(r_tr,90), (r_tr>1).mean(), np.median(r_tg), np.percentile(r_tg,90), (r_tg>1).mean()))
```