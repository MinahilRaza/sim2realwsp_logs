HYPOTHESIS: The 2-step action delay (with halved stiffness) destabilises a slow closed-loop mode of the policy (period about 10-14 steps), visible as a wobble in hold and approach; this, together with the early, high grasp, causes low holds, slips and missed grasps. Which input loop carries the slow mode is still to be pinned down.

Scaling the policy's velocity reading barely moves the target slow mode (hold |λ| 1.064 → 1.067 at α = 0.5; approach 1.046 → 1.041), so velocity damping is not what destabilises it. Weakening joint_acc does not help either. That suggests the slow mode comes from the position and orientation feedback loops (including cross-joint coupling through eef/quat inputs) acting through the delay, or that a similar slow mode already exists in training and is simply hidden behind the Nyquist dither in my "largest |λ|" summary. I'll print the full set of near-unit-circle eigenvalues (|λ| > 0.9) for a few representative hold states under both plants, to compare the slow modes directly. I'll also decompose which input group dominates the slow mode's eigenvector sensitivity, by zeroing the Jacobian of one group at a time (position via raw q, via cos/sin, via eef/quat, cube/g2c) and recomputing the target slow-mode |λ|.

```python
def jac_groups(W,o,phase):
    q=o[10:17]
    base={'jpos':np.zeros((60,7)),'cossin':np.zeros((60,7)),'eef':np.zeros((60,7)),'quat':np.zeros((60,7)),'cube':np.zeros((60,7))}
    base['jpos'][10:17]=np.eye(7); base['cossin'][17:24]=np.diag(-np.sin(q)); base['cossin'][24:31]=np.diag(np.cos(q))
    base['eef'][45:48]=Jeef.T; base['quat'][48:52]=Jquat.T; base['quat'][52:56]=Jqs.T
    if phase=='hold': base['cube'][0:3]=Jeef.T
    else: base['cube'][7:10]=-Jeef.T
    Jg={k:policy_jac_dirs(W,o,C,1e-3) for k,C in base.items()}
    Cv=np.zeros((60,7)); Cv[31:38]=np.eye(7); Ca=np.zeros((60,7)); Ca[38:45]=np.eye(7)
    return Jg, policy_jac_dirs(W,o,Cv,1e-3), policy_jac_dirs(W,o,Ca,1e-2)
idx=np.random.default_rng(1).choice(len(Shold_tg),60,replace=False)
rows=[]
for i in idx:
    o=Shold_tg[i]; Jg,Jv,Ja=jac_groups(Worig,o,'hold'); Jq=sum(Jg.values())
    r={}
    for k,(kp,kd,c,d) in pl.items():
        ev=np.linalg.eigvals(closed_loop(Jq,Jv,Ja,kp,kd,c,d))
        slow=ev[np.abs(np.angle(ev))<2*np.pi*0.25]; r[k+'_slow']=np.abs(slow).max()
        r[k+'_max']=np.abs(ev).max()
    for g in Jg:
        Jq2=Jq-Jg[g]; ev=np.linalg.eigvals(closed_loop(Jq2,Jv,Ja,25,10,1,2)); slow=ev[np.abs(np.angle(ev))<2*np.pi*0.25]
        r['tg_slow_no_'+g]=np.abs(slow).max()
    ev=np.linalg.eigvals(closed_loop(Jq,Jv*0,Ja,25,10,1,2)); slow=ev[np.abs(np.angle(ev))<2*np.pi*0.25]; r['tg_slow_no_vel']=np.abs(slow).max()
    ev=np.linalg.eigvals(closed_loop(Jq,Jv,Ja*0,25,10,1,2)); slow=ev[np.abs(np.angle(ev))<2*np.pi*0.25]; r['tg_slow_no_acc']=np.abs(slow).max()
    ev=np.linalg.eigvals(closed_loop(Jq*0,Jv,Ja,25,10,1,2)); slow=ev[np.abs(np.angle(ev))<2*np.pi*0.25]; r['tg_slow_no_pos']=np.abs(slow).max()
    rows.append(r)
print(pd.DataFrame(rows).median().round(3).to_string())
print('frac train slow-mode>1:', (pd.DataFrame(rows)['train_slow']>1).mean(), ' target slow-mode>1:', (pd.DataFrame(rows)['target_slow']>1).mean())
```