HYPOTHESIS: The target handle resists turning (stiff, heavily damped joint); when pushed, the lever's reaction shoves the compliant eef toward the robot, so the lever (which in training sits between the two fingers, close to the door-side finger) escapes the finger gap and the eef slides off at ≈0.9 rad; the policy's push is additionally gated by the spurious finger-opening cue and the fingers close in the target, which shrinks the gap that could retain the lever.

The orientation result is important: the fingers point down and close along the world y axis (door–robot direction), so the lever lies between the two fingers, ~1.9 cm toward the door from the grip centre and ~1.5 cm from the door-side finger pad; a drift of dy to −0.035…−0.045 moves the lever past the door-side finger and the eef loses it. Keeping the fingers fully open therefore maximises the retention margin and, as the eef drifts, the door-side finger is what should catch the lever — so finger opening is mechanically relevant, not just a perception cue. Before building the a7 edit I need the gripper controller model (integrator of sign(a7) at some speed vs direct position servo) to predict finger positions from a7 commands; I estimate it from free-space steps (no contact) with lagged regression on the data.

```python
# gripper dynamics in free space (approach phase, d>0.07, t>=1): regress dgrip on a7 sign history and current position
rows=[]
for e in range(100):
    for t in range(2,60):
        if D_tr[e,t]>0.07:
            rows.append([Otr[e,t+1,60]-Otr[e,t,60], np.sign(Atr[e,t,7]), np.sign(Atr[e,t-1,7]), np.sign(Atr[e,t-2,7]), Otr[e,t,60], Atr[e,t,7], Otr[e,t,62]])
G=np.array(rows); print('n',len(G))
dg=G[:,0]
for k,name in ((1,'sign a7(t)'),(2,'sign a7(t-1)'),(3,'sign a7(t-2)')):
    print(f'{name}: mean dgrip | +: {dg[G[:,k]>0].mean()*1000:+.3f} mm  | -: {dg[G[:,k]<0].mean()*1000:+.3f} mm')
# in steps where grip is away from limits (0.005<grip<0.035)
mid=(G[:,4]>0.005)&(G[:,4]<0.035)
print('mid-range only: + %.3f mm  - %.3f mm'%(dg[mid&(G[:,2]>0)].mean()*1000, dg[mid&(G[:,2]<0)].mean()*1000))
# direct servo test: within mid-range, correlation of dgrip with (target(a7)-grip) where target=0.02*(1-a7)
tgt=0.02*(1-G[:,5]); print('corr(dgrip, target-grip) mid:', np.corrcoef(dg[mid], (tgt-G[:,4])[mid])[0,1].round(3), ' corr(dgrip, sign a7(t-1)) mid:', np.corrcoef(dg[mid], G[mid,2])[0,1].round(3), ' corr(dgrip, gripvel) mid:', np.corrcoef(dg[mid], G[mid,6])[0,1].round(3))
# cumulative: per-episode, from t=30 to 55: count of negative-sign steps vs total opening
cum=[]
for e in range(100):
    s=np.sign(Atr[e,30:55,7]); cum.append([(s<0).sum(), Otr[e,55,60]-Otr[e,30,60]])
cum=np.array(cum); print('corr(#open steps 30-55, grip change 30-55)=%.2f'%np.corrcoef(cum[:,0],cum[:,1])[0,1], ' mean grip change %.3f for mean #open %.1f of 25'%(cum[:,1].mean(),cum[:,0].mean()))
```