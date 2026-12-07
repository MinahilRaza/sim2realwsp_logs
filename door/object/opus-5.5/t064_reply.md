HYPOTHESIS: The target handle has a return spring (with stiction) that the training handle lacks, so the lever no longer stays between the open fingers and holds them open, as it does throughout training turns. Under the policy's roughly 50/50 gripper commands the free fingers drift closed, and the policy, whose turning drive is gated by "fingers wide open", stops pushing.

The finger servo in target turning is close to sign-driven: negative commands open the fingers by about +0.0006-0.0008 m/step and positive commands close them by about -0.0008-0.0012 m/step. The policy's command is positive about half the time in both environments (49-51%), but only in the target do the fingers actually close (turning width 0.041 vs 0.062 m). So the fingers should settle where the policy's gripper output changes sign.

Two quantities settle the gripper-bias route on target turning states:
1. The closed-loop finger set point, i.e. the finger position at which the gripper command crosses zero, for gripper output bias shifts of 0, -0.2, -0.4 and -0.6.
2. The turning strength the policy produces at that set point.

The fix looks viable if a moderate shift moves the set point to a training-like width (about 0.06 m) and restores strength near 0.9. If the set point is insensitive to the shift, or strength stays low, it does not.

```python
fgrid = np.linspace(0.0, 0.04, 21)
def setpoint_and_strength(X, shift, Wd=W0):
    cmds=[]; strs=[]
    for f in fgrid:
        Y=X.copy(); Y[:,gq.start]=f; Y[:,gq.start+1]=-f; Y[:,S('gripper_qvel')]=0
        A=policy_forward(Wd,Y)[5]
        cmds.append(A[:,7]+shift); strs.append(strength(np.clip(A,-1,1)))
    cmds=np.array(cmds); strs=np.array(strs)      # (21,N)
    # set point: largest f where cmd<0 (opening) below it ... find first crossing from <=0 to >0 scanning upward
    sp=np.empty(X.shape[0]); st=np.empty(X.shape[0])
    for i in range(X.shape[0]):
        c=cmds[:,i]; pos=np.where(c>0)[0]
        j = pos[0] if len(pos) else len(fgrid)-1
        sp[i]=fgrid[j]; st[i]=strs[j,i]
    return sp, st
rng=np.random.default_rng(0); sub=rng.choice(len(Xtg),1500,replace=False)
subr=rng.choice(len(Xtr),1500,replace=False)
for shift in [0,-0.2,-0.4,-0.6]:
    sp,st=setpoint_and_strength(Xtg[sub],shift); spr,str_=setpoint_and_strength(Xtr[subr],shift)
    print(f'shift {shift:+.1f}: TARGET turn set point finger median {np.median(sp):.4f} (pct25 {np.percentile(sp,25):.4f}) strength {st.mean():.3f} | TRAIN turn set point {np.median(spr):.4f} strength {str_.mean():.3f}')
print('actual target turning strength', strength(policy_act(W0,Xtg[sub])).mean().round(3), 'train', strength(policy_act(W0,Xtr[subr])).mean().round(3))
```