HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's anticipatory close is effectively timed in absolute height for the training carton's top, and the network has no carton-height pathway, so it closes at or above the shorter carton's tapered top and the grasps pinch, miss or slip.

The Fix A gate behaves as designed. The penalty on the gripper pre-activation is 0 for s ≤ -0.02, -0.08 at -0.015, -2.1 at -0.010 and -3.5 at s ≥ -0.005. The repurposing residue on arm actions is small (mean |Δa| 0.011, p99 0.11, max 0.39) against natural step-to-step action changes of ~1.0. Now the behavioural offline check of the gripper decision. (1) In every target episode, in the window from 15 steps before the first clamp to the clamp, what fraction of closing commands (a7 > 0) become opening, and at which s? For seeds 1, 15, 25, 35, 37 the commands leading to the fatal high clamp should mostly flip. (2) At successful clamps (s ≈ -0.03) and throughout grasp, lift and carry, the gripper sign should be unchanged. (3) In training, I'll count sign flips by phase to see how much of the training behaviour the gate touches.

```python
gO = policy_forward(Worig, allobs)[5][:,7]; gA_ = oA[:,7]
ntr = 100*500
def flips_report(Wt_out, label):
    g_new = Wt_out
    for name,ob,ph,sg,off,E in [('train',otr,tr['phases'],str_,0,100),('target',otg,tg['phases'],stg_,ntr,20)]:
        go = gO[off:off+E*500].reshape(E,500); gn = g_new[off:off+E*500].reshape(E,500)
        flip = (go>0)&(gn<=0); flip2=(go<=0)&(gn>0)
        anyph = ph.any(-1)
        grasp_or_later = np.zeros_like(flip)
        for e in range(E):
            fs = ph[e,:,1].argmax() if ph[e,:,1].any() else 500
            grasp_or_later[e,fs:] = True
        print(f'{label} {name}: close->open flips {flip.sum()} ({flip.mean()*100:.2f}% of steps); open->close {flip2.sum()}; flips while grasp/lift/carry phase {(flip & (ph[:,:,1]|ph[:,:,2]|ph[:,:,3])).sum()}; flips with s<-0.02: {(flip & (sg<-0.02)).sum()}; flips in steps<30: {flip[:,:30].sum()}')
    return
flips_report(gA_, 'FixA')
# target fatal windows
goT = gO[ntr:].reshape(20,500); gnT = gA_[ntr:].reshape(20,500)
for i,s in enumerate(seeds):
    t = int(cltg.loc[i,'tclamp'])
    if t<0: continue
    w = slice(max(t-15,0), t+1)
    c_o = (goT[i,w]>0).sum(); c_n = (gnT[i,w]>0).sum()
    print(f'seed {s:2d} succ {int(tg["success"][i])} clamp s={stg_[i,t]:+.3f}: closing cmds in [t-15,t] orig {c_o:2d} -> edited {c_n:2d}; g at clamp orig {goT[i,t]:+.2f} new {gnT[i,t]:+.2f}')
```