HYPOTHESIS: The ±0.15 per-axis velocity clip, together with 2-4 times more base latency, makes the policy execute a different base twist than it intends: unsaturated corrective components such as forward vx are inflated relative to the saturated strafe or turn. This feeds contact errors, hand strikes and goal-yaw overshoots that cost laps; Fix A (velocity outputs × 0.5, last_action inputs × 2) restores the intended twist.

Of the 67 goal-yaw crossings in the target, 46% were preceded by a second in which most executed commands were distorted by more than 10°. Forward vx was inflated (executed relative share 0.43 vs intended 0.33), and the crossings split between the sweep-left mode (36%) and circling (34%). This supports Fix A as acting on the overshoot mechanism, though not as the sole cause. Output rescaling below 0.5 cannot lower the saturated speed: the controller still clips at 0.15 for large raw outputs, and smaller scales would only distort direction again. So s = 0.15/0.3 = 0.5 is the principled gain. Next I'll do the robustness check of Fix A by task phase (approach before contact, pushing, near goal with corner_max < 0.15 m, settled), in both target and training data. For each I'll report how often the executed command direction changes by more than 10° vs the current behaviour, the speed ratio, and whether arm outputs stay identical. I'll also compare a variant without the last_action compensation, to show that compensation is needed to keep the policy's internal dynamics unchanged.

```python
def phase_masks_target(k):
    p=P[k]; n=len(p); ph=G['phases'][k,:n]; pf=G['phase_first_step'][k]
    idx=np.arange(n); cm=p.corner_max.to_numpy()
    appr=idx<(pf[0] if pf[0]>=0 else n); near_goal=cm<0.15
    return {'approach':appr,'push(not near goal)':(~appr)&(~near_goal),'near goal':(~appr)&near_goal}
def eval_variant(Wv, comp_scale, obs, raw0):
    o=obs.copy(); o[:,34:37]*=comp_scale
    out=policy_forward(Wv,o)[-1]
    ex=np.clip(0.3*np.clip(out[:,:3],-1,1),-0.15,0.15)
    return out, ex
# variant without compensation: only W3/b3 rows scaled
W3n=load_original('W3').copy(); b3n=load_original('b3').copy(); W3n[0:3]*=0.5; b3n[0:3]*=0.5
WAn={**W,'W3':W3n,'b3':b3n}
rows=[]
for k in range(16):
    o=G['obs'][k,:len(P[k])]; raw0=G['actions'][k,:len(P[k])]
    ex0=np.clip(0.3*np.clip(raw0[:,:3],-1,1),-0.15,0.15)
    outA,exA=eval_variant(WA,0.5,o,raw0)
    outN,exN=eval_variant(WAn,0.5,o,raw0)
    for ph,m in phase_masks_target(k).items():
        if m.sum()<20: continue
        angA,okA=twist_angle(exA[m],ex0[m]); angN,okN=twist_angle(exN[m],exA[m])
        rows.append(dict(k=k,phase=ph,n=m.sum(),A_dirchange=np.mean(angA[okA]>10),A_speed_ratio=np.linalg.norm(exA[m],axis=1).mean()/np.linalg.norm(ex0[m],axis=1).mean(),
                         A_arm_maxdiff=np.abs(outA[m,3:]-raw0[m,3:]).max(),noComp_vs_A_dirchange=np.mean(angN[okN]>10),
                         noComp_signflip_vywz=np.mean(np.sign(outN[m,1:3])!=np.sign(outA[m,1:3]))))
ph=pd.DataFrame(rows); print(ph.groupby('phase')[['n','A_dirchange','A_speed_ratio','A_arm_maxdiff','noComp_vs_A_dirchange','noComp_signflip_vywz']].agg({'n':'sum','A_dirchange':'mean','A_speed_ratio':'mean','A_arm_maxdiff':'max','noComp_vs_A_dirchange':'mean','noComp_signflip_vywz':'mean'}).round(3).to_string())
```