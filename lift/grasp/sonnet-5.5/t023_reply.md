HYPOTHESIS: the policy's hold phase is a period-2 (10 Hz) bang-bang oscillation on several joints, shared by both environments; the target-specific failure is that after a first grasp at the wrong height (hand above the cube centre) the policy does not lift to a safe height and the heavier cube slips.

The replay is exact once clipped, so my forward pass is correct. The hold-phase actions alternate ±1 on joint 2 every step (lag-1 autocorrelation -0.92) in both environments, so the policy sits in a limit cycle driven by the joint_acc and joint_vel feedback, with a mean offset that moves slightly in the target. To understand what the lift command looks like in the failing target episodes, I want the end-effector vertical command. I'll estimate a local Jacobian from the data by regressing next-step eef z change on the commanded actions (using free-space training transitions), then compare the implied vertical command in ep 6 and ep 15 (target) with their training twins during steps 95-140.

```python
# data-driven vertical Jacobian: d eef_z / d action_j per control step (free-space + hold, training)
Xs=[];Ys=[]
for e in range(100):
    o=tr['obs'][e]; a=tr['actions'][e]
    dz = o[1:,47]-o[:-1,47]
    # exclude fast-chatter ambiguities: use all steps; features: actions at t and t-1 (control lag), joint pos for local scaling
    Xs.append(np.concatenate([a[1:-1,:7], a[:-2,:7]],1)); Ys.append(dz[1:])
Xs=np.concatenate(Xs); Ys=np.concatenate(Ys)
cz,*_ = np.linalg.lstsq(Xs,Ys,rcond=None)
print('dz/da (this step):', (cz[:7]*1000).round(3), 'mm per unit action'); print('dz/da (prev step):', (cz[7:]*1000).round(3))
print('R2', 1-((Ys-Xs@cz)**2).sum()/((Ys-Ys.mean())**2).sum())
def zcmd(a): return (a[:,:7]*cz[:7]).sum(1)*1000
for e in [6,15]:
    print(f'ep{e}: t | z-cmd (mm/step) tr/tg (smoothed 4) | eef z tr/tg | g2c z tr/tg | a7 tr/tg')
    zt=zcmd(A_tr[e]); zg=zcmd(A_tg[e])
    sm=lambda x,t: x[t-3:t+1].mean()
    for t in range(92,140,4):
        print(t, sm(zt,t).round(2), sm(zg,t).round(2), '|', O_tr[e,t,47].round(3), O_tg[e,t,47].round(3), '|', O_tr[e,t,9].round(3), O_tg[e,t,9].round(3), '|', A_tr[e,t-3:t+1,7].mean().round(2), A_tg[e,t-3:t+1,7].mean().round(2))
```