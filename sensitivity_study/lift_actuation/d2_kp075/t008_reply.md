HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) turns the policy's high-gain joint_vel/joint_acc feedback into a slow limit cycle. It wobbles the approach, mis-times the close/lift and opens the gripper while holding.

The linear loop analysis reproduces both observations. In training the loop has a fast mode with period 2.0 steps (the harmless chatter seen in training). In the target almost all states are unstable with a period of about 9 to 10 steps, so the wobble is a delay limit cycle. Before choosing an edit I measure how much each pathway contributes, with counterfactual gains. I scale joint_acc and joint_vel columns of W0, and separately add an anticipation term (joint_vel columns also carry the predicted 2-step displacement of every kinematic input, built from the fitted kinematics). If removing the acc/vel pathway or adding the lead lowers the target spectral radius below 1 while the training loop stays sane, these are the right components to edit.

```python
def edit_W(W,acc=1.,vel=1.,tau=0.,grip_lead=0.,held=False,D=None):
    """acc/vel: scale factor on the joint_acc / joint_vel columns of W0.
       tau: anticipation time; joint_vel columns additionally carry W0*d(obs)/dq * tau  (what the kinematic inputs will be tau s ahead)"""
    W={k:v.copy() for k,v in W.items()}; W0=W['W0']; b0=W['b0']; mean=NORM['obs_mean']; W0o=W0.copy()
    # the scaling of a column keeps the mean (normalised 0) as reference -> no b0 change needed
    W0[:,38:45]=W0o[:,38:45]*acc; W0[:,31:38]=W0o[:,31:38]*vel
    if tau:
        Dq=featJ(q0,held) if D is None else D
        add=(W0o/sd[None])@Dq*tau          # raw-velocity gain (256,7)
        W0[:,31:38]+=add*sd[None,31:38]; b0+=add@mean[31:38]
    if grip_lead:
        add=(W0o[:,56:58]/sd[None,56:58])*grip_lead
        W0[:,58:60]+=add*sd[None,58:60]; b0+=add@mean[58:60]
    return W
cands={'orig':Wo,
 'acc0':edit_W(Wo,acc=0),'acc.5':edit_W(Wo,acc=.5),'vel.5':edit_W(Wo,vel=.5),'acc0 vel.5':edit_W(Wo,acc=0,vel=.5),'acc0 vel0':edit_W(Wo,acc=0,vel=0),
 'tau.05':edit_W(Wo,tau=.05),'tau.1':edit_W(Wo,tau=.1),'tau.15':edit_W(Wo,tau=.15),
 'acc0 tau.1':edit_W(Wo,acc=0,tau=.1),'acc.5 tau.1':edit_W(Wo,acc=.5,tau=.1),'acc0 vel.5 tau.1':edit_W(Wo,acc=0,vel=.5,tau=.1),'acc0 vel1 tau.2':edit_W(Wo,acc=0,tau=.2)}
for nm,S_,held in [('approach',ap,False),('grasp',gr,False),('hold',ho,True)]:
    print(nm)
    for c,Wc in cands.items():
        a=scan(Wc,S_,held,37.5,2); b=scan(Wc,S_,held,50,0)
        print('  %-18s target med %.3f p90 %.3f per %.1f frac>1 %.2f | train med %.3f p90 %.3f frac>1 %.2f'%(c,*a,*[b[i] for i in (0,1,3)]))
```