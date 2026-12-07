HYPOTHESIS: the policy times its gripper from the joint-velocity profile; the target arm's 2-step delay and ~0.72× speed make the slow descent read as "arrival", so the gripper closes too high/off-centre (toppling or corner-grasping the carton); reading velocities on the training scale (W0 velocity columns ×1/0.72) should restore the timing.

The carry analysis shows the target carry is just slower (eef y-speed 0.09 vs 0.14 m/s) with the same path shape; cartons enter the compartment y-range at x≈0.08–0.14 in both environments and are moved to x<0.10 before release, so the carry/release logic is not the main problem (ep 13 is an isolated lateral deviation). I will now characterise where in the task the candidate edits change the actions (transit, final approach, hold/lift, carry, after release) on both training and target states, for the velocity rescale alone and combined with attenuating the acceleration channel, and check how much the acceleration pathway contributes at all. I expect the velocity rescale to change the gripper mostly in the final approach (desired) and joint actions only mildly; if the acceleration pathway contributes little in training, attenuating it is a cheap way to remove a channel whose statistics are badly altered by the delay.

```python
def phase_labels(o,a,ph,pf):
    E,T=o.shape[:2]; lab=np.full((E,T),-1)
    for e in range(E):
        fc=first_commit(a[e]); fc=fc if fc>0 else 150
        g=pf[e,1]; rel=None
        lab[e,:max(fc-15,0)]=0; lab[e,max(fc-15,0):fc]=1
        if g>0:
            lab[e,fc:g]=1
            tc=pf[e,3] if pf[e,3]>0 else min(g+60,T)
            lab[e,g:tc]=2; lab[e,tc:]=3
            k=np.where(a[e,tc:,7]<0)[0]
            if len(k): lab[e,tc+k[0]:]=4
        else: lab[e,fc:]=5
    return lab
names_ph=['transit','final approach','hold/lift','carry','after release','no grasp']
lab_tr=phase_labels(tr['obs'],tr['actions'],tr['phases'],tr['phase_first_step']); lab_tg=phase_labels(tg['obs'],tg['actions'],tg['phases'],tg['phase_first_step'])
def dact(o,W_): 
    return policy_act(W_,o.reshape(-1,64)).reshape(o.shape[0],o.shape[1],8)
A0_tr=dact(tr['obs'],W); A0_tg=dact(tg['obs'],W)
cands2={'vel1.39':scaled_W(1.39,1.0),'acc0':scaled_W(1.0,0.0),'acc0.5':scaled_W(1.0,0.5),'vel1.39_acc0.5':scaled_W(1.39,0.5)}
for k,W_ in cands2.items():
    A_tr=dact(tr['obs'],W_); A_tg=dact(tg['obs'],W_)
    print('==',k)
    for p in range(6):
        m1=lab_tr==p; m2=lab_tg==p
        s1=f'joints {np.abs(A_tr[m1][:,:7]-A0_tr[m1][:,:7]).mean():.3f} grip {np.abs(A_tr[m1][:,7]-A0_tr[m1][:,7]).mean():.3f} signflip {np.mean(np.sign(A_tr[m1][:,7])!=np.sign(A0_tr[m1][:,7])):.3f}' if m1.sum() else '-'
        s2=f'joints {np.abs(A_tg[m2][:,:7]-A0_tg[m2][:,:7]).mean():.3f} grip {np.abs(A_tg[m2][:,7]-A0_tg[m2][:,7]).mean():.3f} signflip {np.mean(np.sign(A_tg[m2][:,7])!=np.sign(A0_tg[m2][:,7])):.3f}' if m2.sum() else '-'
        print(f'  {names_ph[p]:15s} train: {s1} | target: {s2}')
```