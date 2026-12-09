HYPOTHESIS: The near-goal 4–5 Hz oscillation on the robot is driven by the policy's velocity read-outs (joint velocities and fingertip velocity, plus the rattling gripper velocity f1x qd). Their high-frequency loop gain is too large for the robot's command path (`predict(0.2)` passing ~80% of the filtered target directly, sampled at ~9.2 Hz near the policy's natural 5 Hz dither).

The return-difference analysis separates the two fixes cleanly. Velocity read-out scaling (A) raises the robot's high-band margin min|1−λ| from 0.06 to 0.41 (oscillating H) or 0.53 (calm H) at κ = 0.5, while the low band (0.53–0.56) and mid band (0.72–0.86) stay unchanged. At κ = 0.5 the high band reaches about the same margin as the bands that limit stability anyway, which is a principled stopping point: going to 0.4 adds little. The output low-pass (B) trades the high-band problem for a worse mid band (0.30–0.38 at β = 0.5–0.7), so A is preferred. Before saving A, I will check one more possible improvement: goal 0 fails identically in both environments while the policy saturates its unapplied body-pitch command. I will test counterfactually whether the arm part of the policy is "anticipating" that body pitch through the action history. I will overwrite the body entries of act_hist with 0 at the recorded goal-0 hold states and see whether the commanded fingertip (FK of θ_des) moves toward the goal. I will also check the static sensitivity to the robot's gripper-position offset (−0.012 vs −0.003 rad).

```python
def commanded_tip(Wd, o):
    a=np.clip(policy_forward(Wd,o)[-1][:,:6],-1,1); th=center+a*half
    f1=o[:,F['hist5_arm_q_rel'].start+6]
    return np.array([fk(np.r_[th[i],f1[i]])[0] for i in range(len(o))])
BODY_AH=np.array([F[f'act_hist{i}'].start+j for i in range(10) for j in (6,7,8)])
for D,name,e in [(tr,'TR',0),(tg,'TG',0),(tg,'TG',4)]:
    L=int(D['length'][e]); o=D['obs'][e,L-60:L].copy(); g=o[:,F['hist5_target_b']]
    tip=g-o[:,F['hist5_err5']]/5
    p0=commanded_tip(W_orig,o)
    for val in [0.0,-1.0]:
        o2=o.copy(); o2[:,BODY_AH]=val
        p1=commanded_tip(W_orig,o2)
        print(name,e,f'body act_hist:={val}: |cmd tip - goal| orig {np.linalg.norm(p0-g,axis=1).mean():.3f} -> {np.linalg.norm(p1-g,axis=1).mean():.3f}; actual tip dist {np.linalg.norm(tip-g,axis=1).mean():.3f}')
# static sensitivity to f1x position offset
f1q=GC['f1x_q']; S=S_tr[idx_tr]
a0=policy_forward(W_orig,S)[-1][:,:6]; S2=S.copy(); S2[:,f1q]+=-0.009; a1=policy_forward(W_orig,S2)[-1][:,:6]
print('f1x q offset -0.009 rad: mean |dtheta| per joint (rad)', np.round(np.abs((a1-a0)*half).mean(0),4))
```