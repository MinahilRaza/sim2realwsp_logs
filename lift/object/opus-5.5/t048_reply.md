HYPOTHESIS: The target cube is larger and much heavier. With the grasp mode on, its extra payload torque makes the arm sag (the policy has only proportional height feedback), leaving episodes near the 0.84 m threshold. Separately, the larger cube footprint causes approach collisions (ep2).

The per-episode raise counterfactual gives a height-feedback gain of about 0.06 per cm. My notes say 0.15 per cm. So E1's predicted rise is 11.5 mm here versus 4.4 mm before, and E2's is 16.5 mm. The difference matters. With a gain of 0.06/cm, the extra load (0.069) alone explains the whole observed 1.0–1.4 cm carry sag. E1 would then fully restore the training carry height (target min final z 0.851), and E2 would overshoot. With 0.15/cm, E2's extra scaling is needed. The raise I just used moves the joints along the minimum-norm Jz direction and updates only the z positions. That direction also changes the gripper's pitch and x/y, so it is not a clean raise. The physically correct counterfactual is the arm's actual equilibrium shift in all 7 joints. All joints share the same impedance gain, and the policy reacts through every input that moves with the arm. I will estimate the kinematic Jacobians from carry-phase data by linear regression, a model of the robot and not of the policy: eef position, both eef quaternions, cube position and cube quaternion against joint changes. Then I compute each episode's 7×7 action sensitivity M = ∂a/∂q, with all arm-dependent observations moved consistently. The predicted equilibrium shift is dq = −M⁻¹F for each edit's feedforward F. If the 7-D rise for E1 is about 10 mm, E1 alone suffices and E2's extra scaling is not justified. If it is about 4–5 mm, the notes' gain was right.

```python
# 1) kinematic Jacobians from carry data (model of robot kinematics, not of the policy)
fe, fq, fqs = OBS_FIELDS['eef_pos'], OBS_FIELDS['eef_quat'], OBS_FIELDS['eef_quat_site']
fc, fcq = OBS_FIELDS['cube_pos'], OBS_FIELDS['cube_quat']
Xk, Yk = [], []
for D_ in [tr, tg]:
    O = D_['obs']; h1o,_ = run(orig, O)
    for e in range(O.shape[0]):
        m_ = (h1o[e,150:499,125] > 0.9) & (O[e,150:499,2] > 0.83) & (h1o[e,151:500,125] > 0.9)
        t_ = np.arange(150,499)[m_]
        if len(t_) < 10: continue
        dq_ = O[e,t_+1][:,jp] - O[e,t_][:,jp]
        Yv = np.concatenate([O[e,:,fe], O[e,:,fq], O[e,:,fqs], O[e,:,fc], O[e,:,fcq]], 1)
        Xk.append(dq_); Yk.append(Yv[t_+1]-Yv[t_])
Xk = np.concatenate(Xk); Yk = np.concatenate(Yk)
keep = np.abs(Yk[:,14:18]).max(1) < 0.05   # drop quaternion sign flips / grasp slips
Jk, *_ = np.linalg.lstsq(Xk[keep], Yk[keep], rcond=None); Jk = Jk.T   # (18,7)
pred_ = Xk[keep] @ Jk.T
r2 = 1 - ((Yk[keep]-pred_)**2).sum(0)/((Yk[keep]-Yk[keep].mean(0))**2).sum(0)
print('n', keep.sum(), 'R2 eef_pos', r2[0:3].round(3), 'eef_quat', r2[3:7].round(3), 'site', r2[7:11].round(3), 'cube_pos', r2[11:14].round(3), 'cube_quat', r2[14:18].round(3))
print('Jz(fitted) ', Jk[2].round(4), '\nJz(stored) ', Jz.round(4))
def move_obs(O, dq):
    O2 = O.copy(); q = O2[..., jp] + dq
    O2[..., jp] = q; O2[..., jc] = np.cos(q); O2[..., js_] = np.sin(q)
    dy = Jk @ dq
    O2[..., fe] += dy[0:3]; O2[..., fq] += dy[3:7]; O2[..., fqs] += dy[7:11]; O2[..., fc] += dy[11:14]; O2[..., fcq] += dy[14:18]
    return O2
# 2) per-episode 7x7 action sensitivity and equilibrium shift
hq = 0.002
F7 = {'E1': dA, 'E2': dA*s_fac}
eq = {}
for env, D_ in [('target',tg),('train',tr)]:
    O = D_['obs']; h1o,_ = run(orig, O); rows_=[]
    for e in range(O.shape[0]):
        sel_ = np.arange(250,451); sel_ = sel_[(h1o[e,sel_,125] > 0.9) & (O[e,sel_,2] > 0.83)]
        if len(sel_) < 50: rows_.append([e]+[np.nan]*5); continue
        Oe = O[e, sel_]; a0_ = policy_act(orig, Oe)[:, :7].mean(0) if False else np.asarray(policy_forward(orig, Oe)[5])[:,:7].mean(0)
        M = np.zeros((7,7))
        for j_ in range(7):
            dqv = np.zeros(7); dqv[j_] = hq
            ap = np.asarray(policy_forward(orig, move_obs(Oe, dqv))[5])[:,:7].mean(0)
            am = np.asarray(policy_forward(orig, move_obs(Oe, -dqv))[5])[:,:7].mean(0)
            M[:, j_] = (ap-am)/(2*hq)
        out_r = [e, np.linalg.cond(M)]
        for nm_, F in F7.items():
            dq_eq = -np.linalg.solve(M, F)
            out_r += [(Jk[2] @ dq_eq)*1000]
        # 1-D gain along the joint direction the feedforward pushes (dq ∝ dA)
        u_ = dA/np.linalg.norm(dA)
        ap = np.asarray(policy_forward(orig, move_obs(Oe, u_*0.005))[5])[:,:7].mean(0)
        am = np.asarray(policy_forward(orig, move_obs(Oe, -u_*0.005))[5])[:,:7].mean(0)
        out_r += [np.linalg.norm(Jk[2]@u_)*0, ((ap-am)/0.01) @ u_]
        rows_.append(out_r)
    eq[env] = np.array(rows_, float)
for env in ['target','train']:
    E_ = eq[env]; ok = ~np.isnan(E_[:,1])
    print(env, 'cond(M) median %.1f' % np.nanmedian(E_[:,1]), '| 7-D rise mm E1 median %.1f [%.1f, %.1f]  E2 median %.1f [%.1f, %.1f]' % (
        np.nanmedian(E_[:,2]), np.nanpercentile(E_[:,2],5), np.nanpercentile(E_[:,2],95), np.nanmedian(E_[:,3]), np.nanpercentile(E_[:,3],5), np.nanpercentile(E_[:,3],95)),
        '| u.M.u median %.2f' % np.nanmedian(E_[:,5]))
print('target per-ep 7-D rise E1 (mm):', np.round(eq['target'][:,2],1).tolist())
```