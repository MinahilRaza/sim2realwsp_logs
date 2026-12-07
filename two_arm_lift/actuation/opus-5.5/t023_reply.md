HYPOTHESIS: robot0's joint damping is halved in the target environment. The policy's commands play out with less damping, and the policy also reads inflated joint velocities and accelerations, so its closed loop departs from the one it was trained in.

The spectral radius alone does not tell much: it sits at ≈ 1.0 even in training, because the 7-DOF arm has uncontrolled null-space directions. Still, the upper tail grows under the target plant (p90 1.105 → 1.242, share > 1 from 0.49 to 0.62). A sharper and fairer criterion is to compare the whole linearised one-step closed-loop map (21×21: q, v, previous goal) of each candidate under the target plant with the original policy's map under the training plant, which is the closed loop the policy was trained in. I will measure the relative distance over 1 and 4 steps. I will evaluate several fundamentally different fixes on this: A (damping channel with s = 0.87, K = 2); C (output gain only, s = 0.87 or 0.5); and E, a pure input-reading correction with no unit repurposing. E removes the extra acceleration Δkd·v that the target plant adds to the joint_acc reading, so the policy perceives training-equivalent accelerations (implemented in the W0 velocity columns and b0). The best fix should bring the distance well below the uncorrected one under the target plant, without being far off on training states.

```python
def closed_loop_M(Jq, Jv, Ja, kd, kp=50.0):
    al, be, ga, de = coeffs(kp, kd); I = np.eye(7); N=len(Jq); Ms=np.zeros((N,21,21))
    Sq = np.hstack([I, np.zeros((7,14))]); Sv = np.hstack([np.zeros((7,7)), I, np.zeros((7,7))])
    for n in range(N):
        Ka = np.hstack([Jq[n] - kp*Ja[n], Jv[n] - kd*Ja[n], kp*Ja[n]])
        Ms[n] = np.vstack([Sq + 0.05*al*Ka + be*Sv, 0.05*ga*Ka + de*Sv, Sq + 0.05*Ka])
    return Ms
# state scaling so that q (rad), v (rad/s), g (rad) comparable: v scaled by T
Dsc = np.diag(np.r_[np.ones(7), 0.05*np.ones(7), np.ones(7)]); Dinv = np.linalg.inv(Dsc)
def mdist(M, Mref, k=1):
    Mk = np.linalg.matrix_power(Dsc@M@Dinv, k); Rk = np.linalg.matrix_power(Dsc@Mref@Dinv, k)
    return np.linalg.norm(Mk - Rk, axis=(1,2)) / np.linalg.norm(Rk - np.eye(21), axis=(1,2))
def build_E(dkd=7.07):
    E = {k: W[k].astype(np.float64).copy() for k in W}
    # corrected acc_j = acc_j - dkd * v_j ; x_acc' = x_acc - dkd*(sig_v x_v + mu_v)/sig_acc
    for j in range(7):
        c = dkd * sig[40+j] / sig[47+j]
        E['W0'][:, 40+j] += -c * E['W0'][:, 47+j]
        E['b0'] += -E['W0'][:, 47+j] * dkd * mu[40+j] / sig[47+j]
    return {k: E[k].astype(W[k].dtype) for k in E}
def build_C(s):
    E = {k: W[k].astype(np.float64).copy() for k in W}; E['W2'][0:7] *= s; E['b2'][0:7] *= s
    return {k: E[k].astype(W[k].dtype) for k in E}
cands = {'orig': W, 'A s.87 K2': A, 'C s.87': build_C(0.87), 'C s.5': build_C(0.5), 'E acc-read': build_E()}
for lab_, OB in [('train states', OBS_free_tr), ('target states', OBS_free_tg)]:
    J0 = jac_robot0(W, OB); Mref = closed_loop_M(*J0[:3], kd=14.14)
    for name, Wx in cands.items():
        Jx = J0 if name=='orig' else jac_robot0(Wx, OB)
        Mt = closed_loop_M(*Jx[:3], kd=7.07); Mtr = closed_loop_M(*Jx[:3], kd=14.14)
        print('%-14s %-12s target-plant dist k1 %.3f k4 %.3f | train-plant dist k1 %.3f k4 %.3f' % (lab_, name, np.median(mdist(Mt,Mref,1)), np.median(mdist(Mt,Mref,4)), np.median(mdist(Mtr,Mref,1)), np.median(mdist(Mtr,Mref,4))))
```