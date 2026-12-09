HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity read-outs having too much high-frequency loop gain for the robot's command path. These read-outs act as motion extrapolation (anticipation) learned to cover the training pipeline's lag, while on the robot the controller already extrapolates the reference 0.2 s ahead and sends at only ~9 Hz. (2) About 20% of the policy's error correction was delegated to body motion that never happens with the body held fixed. The saved edit C (velocity read-outs ×0.5, gripper velocity ×0, error read-out ×1.35) targets both.

C is saved, and only the intended W0 columns differ from the original: qd ×0.5, tip_vel ×0.5, err5 ×1.35, f1x qd 0. All other tensors are unchanged. One observation from earlier supports the "anticipation" reading of the velocity pathway: halving it made the approach command less aggressive (−0.43 cm along the goal direction), i.e. the policy commands further ahead when it sees motion toward the goal. I will test this directly with signed Jacobians at calm training hold states:
- for each joint, ∂θ_j/∂qd_j summed over history frames (in seconds: a positive value means the command leads along the joint's own motion);
- for the fingertip-velocity path, the commanded-tip displacement per unit tip velocity, projected on that velocity (seconds of extrapolation).

Positive horizons of ~0.05–0.2 s would confirm that the velocity read-outs encode anticipation of pipeline lag. Negative values (damping) would weaken this narrative, though not the loop-gain argument.

```python
S=S_tr[idx_tr]; Jx=J_tr[idx_tr]
qd_h=np.zeros(6)
for j in range(6):
    cols_j=[F[f'hist{h}_arm_qd'].start+j for h in range(6)]
    qd_h[j]=np.mean(Jx[:,j][:,cols_j].sum(1))*half[j]
print('own-joint velocity extrapolation horizon dtheta_j/dqd_j (s), orig:', np.round(qd_h,3))
# tip velocity path: commanded tip displacement per unit tip_vel along the same direction
hz=[]
for ax in range(3):
    dv=np.zeros(3); dv[ax]=0.1
    S2=S.copy()
    for h in range(6): S2[:,F[f'hist{h}_tip_vel']]+=dv
    p0=commanded_tip(W_orig,S); p1=commanded_tip(W_orig,S2)
    hz.append(np.mean((p1-p0)[:,ax])/0.1)
print('tip-velocity extrapolation horizon (s) along x,y,z, orig:', np.round(hz,3))
# combined: move the joints with a consistent velocity (qd and tip_vel = J qd) along each joint, measure commanded tip shift along tip motion
hz2=[]
for j in range(6):
    vals=[]
    for s in range(0,len(S),3):
        q7=S[s,F['hist5_arm_q_rel']]+DEF; _,Jt=fk(q7); Jt=Jt[:,:6]
        dq=np.zeros(6); dq[j]=0.1; tv=Jt@dq
        if np.linalg.norm(tv)<1e-3: continue
        o2=S[s].copy()
        for h in range(6):
            o2[F[f'hist{h}_arm_qd'].start+j]+=0.1; o2[F[f'hist{h}_tip_vel']]+=tv
        p0=commanded_tip(W_orig,S[s:s+1])[0]; p1=commanded_tip(W_orig,o2[None])[0]
        vals.append(np.dot(p1-p0,tv)/np.dot(tv,tv))
    hz2.append(np.mean(vals))
print('consistent joint-motion extrapolation horizon (s) per joint (commanded tip shift / tip velocity):', np.round(hz2,3))
```