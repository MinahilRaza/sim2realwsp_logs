HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity read-outs having too much high-frequency loop gain for the robot's command path; edit A addresses this. (2) A smaller, environment-independent part of the hold offset arises because about 20% of the policy's error correction was delegated to body motion that never happens with the body held fixed.

Adding err5 ×1.25 to A shrinks the one-step commanded hold offset only from 3.19 to 2.96 cm. It also makes the approach somewhat more aggressive: the commanded tip moves +0.73 cm further toward the goal on average, versus −0.43 cm for A alone. Clipping is unchanged. A one-step comparison does not show where the arm finally settles, and that is what decides goals 2 and 3. Next I will compute the policy's static equilibrium directly. With perfect tracking at rest (q = θ_des, all velocities 0, all history frames equal, action history constant at the equilibrium action), I solve a* = π(x(a*)) by damped fixed-point iteration from each recorded training hold state, using the given forward kinematics. This is not a dynamics simulation. First I will validate it: the original policy's predicted equilibrium distances should match the observed training hold distances (median ~3.3 cm). Then I will compare A and A + err ×1.25. If the model validates, it tells me whether the err boost moves marginal holds meaningfully below 0.05 m.

```python
def static_equilibrium(Wd, o0, iters=300, damp=0.3):
    o=o0.copy()
    a=np.clip(policy_forward(Wd,o[None])[-1][0],-3,3)
    g=o0[F['hist5_target_b']]; f1=o0[F['hist5_arm_q_rel'].start+6]
    for it in range(iters):
        th=center+np.clip(a[:6],-1,1)*half
        tip,_=fk(np.r_[th,f1+DEF[6]])
        for h in range(6):
            o[F[f'hist{h}_arm_q_rel']]=np.r_[th-DEF[:6], f1]
            o[F[f'hist{h}_arm_qd']]=0; o[F[f'hist{h}_tip_vel']]=0
            o[F[f'hist{h}_err5']]=5*(g-tip)
        for i in range(10): o[F[f'act_hist{i}']]=a
        anew=np.clip(policy_forward(Wd,o[None])[-1][0],-3,3)
        if np.abs(anew-a).max()<1e-6: break
        a=(1-damp)*a+damp*anew
    th=center+np.clip(a[:6],-1,1)*half; tip,_=fk(np.r_[th,f1+DEF[6]])
    return np.linalg.norm(g-tip), np.abs(anew-a).max()
# note: hist arm_q_rel f1x stored relative; DEF[6]=0
res={}
for name,Wd in [('orig',W_orig),('A',Wc),('A+err1.25',WB)]:
    ds=[];conv=[]; obsd=[]
    for e in succ[::2]:
        dd,cv=static_equilibrium(Wd,tr['obs'][e,380]); ds.append(dd); conv.append(cv)
        obsd.append(dist_speed(tr,e)[0][350:400].mean())
    res[name]=np.array(ds)
    print(f'{name}: equilibrium dist (cm) median {np.median(ds)*100:.2f} p90 {np.percentile(ds,90)*100:.2f} max {np.max(ds)*100:.2f}; converged {np.mean(np.array(conv)<1e-4):.2f}; observed hold median {np.median(obsd)*100:.2f}, corr(pred,obs) {np.corrcoef(ds,obsd)[0,1]:.2f}')
```