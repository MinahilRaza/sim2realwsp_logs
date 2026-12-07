HYPOTHESIS: Halved joint stiffness (kp about 25) halves the arm's holding torque per action (stall errors tilt and offset the gripper, which shifts the gripper command up and closes the fingers about 5 mm too high) and slows the arm by sqrt(2), so it sinks about 5 mm less during the closing; the fix is to restore the per-action torque and to delay the closing command accordingly.

The linear analysis shows gain 1.41 is calm everywhere (radius 0.96-1.05, below or near training's 0.97-1.35 values), while gain 2 is close to training's own limit-cycle level (1.08-1.49 versus training 0.97-1.35); adding the velocity/acceleration input calibration makes it clearly worse (1.3-2.5), so I discard the input rescaling as an edit. I will quantify the rest over many states: the spectral radius for gains 1.41 to 2 on a wider set of training and target states, the fraction of hold-phase steps whose gripper command is near zero (how risky a negative gripper bias would be), and how the arm's raw action behaves in the 6 steps after the closing command, since that is where the sink is lost. The outcome that supports a combined edit: a gain around 1.8-2 stays within training's radius distribution, and the hold-phase gripper command leaves room for a bias of about -0.1.

```python
rng=np.random.default_rng(0)
def states(d,n,kind):
    S=[]
    for _ in range(400):
        e=rng.integers(len(d['obs'])); t=rng.integers(20,495); o=d['obs'][e][t]
        dd=np.linalg.norm(o[F['gripper_to_cube_pos']]); lift=o[2]-d['obs'][e][0,2]
        if kind=='descent' and 0.03<o[47]-o[2]<0.10 and dd<0.1 and lift<.005 and o[56]>.038: S.append(o.astype(float))
        if kind=='hold' and lift>0.015 and dd<.03: S.append(o.astype(float))
        if len(S)>=n: break
    return S
for kind in ('descent','hold'):
    sts=states(tr,25,kind); sts_t=states(tg,15,kind)
    print(kind,len(sts),len(sts_t))
    for lab,Wd,kp in (('train',W,50),('target none',W,25),('target g1.41',mk(g=1.41),25),('target g1.6',mk(g=1.6),25),('target g1.8',mk(g=1.8),25),('target g2',mk(g=2),25)):
        r=[closed_loop(Wd,o,kp)[0] for o in sts]
        print('  %-14s radius median %.3f  90%% %.3f  max %.3f'%(lab,np.median(r),np.percentile(r,90),np.max(r)))
# gripper command margin in hold phase
def hold_a7(d):
    v=[]
    for e in range(len(d['obs'])):
        for t in range(150,499):
            o=d['obs'][e][t]
            if o[2]-d['obs'][e][0,2]>0.015 and np.linalg.norm(o[F['gripper_to_cube_pos']])<.03: v.append(policy_forward(W,o[None].astype(float))[-1][0][7])
    return np.array(v)
for n,d in (('train',tr),('target',tg)):
    v=hold_a7(d); print(n,'hold raw a7: n',len(v),'frac<0 %.3f'%(v<0).mean(),'frac 0..0.1 %.3f'%((v>0)&(v<.1)).mean(),'0..0.2 %.3f'%((v>0)&(v<.2)).mean(),'median %.2f'%np.median(v))
# raw arm action after closing command, steps 0..7 (joint1, joint3), train vs target
for n,d,C in (('train',tr,ctr),('target',tg,ctg)):
    R=[]
    for e in range(len(d['obs'])):
        t=int(C[e][0]); 
        if t+8>498: continue
        R.append([policy_forward(W,d['obs'][e][t+k][None].astype(float))[-1][0][[1,3]] for k in range(8)])
    R=np.array(R); print(n,'raw a1 by k',np.median(R[:,:,0],0),'raw a3',np.median(R[:,:,1],0))
```