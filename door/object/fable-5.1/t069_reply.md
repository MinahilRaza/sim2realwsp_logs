HYPOTHESIS: The target handle resists turning so at contact it does not yield under the descending gripper; the fingers (~3.3 cm open) land on top of the ~6.8 cm-wide handle instead of straddling it, the policy then issues sign-neutral a7 so the fingers never admit the handle, and the eef — pushing on top of a resisting handle — is shoved toward the robot and slides off before the latch releases.

Two things to settle before finalising the strength of the edit: (1) in the target, some episodes still have p(a7<0) only 0.57–0.7 near the handle under H4 — I need to see which states those are (if they are the post-slip re-approach states with the eef far below the lever, they would not arise once the handle is caged); (2) the network uses the finger state as an approach clock (arm actions change by ~0.18 if the fingers open 5 steps earlier), so I want the smallest a7 shift that still opens the fingers fully by the time of contact. For that I fit a simple gripper model (integrated sign(a7) command with limited speed, first-order finger lag) on free-space training steps and use it to predict the finger trajectories under the original policy and under H1–H4 on the recorded target states up to contact.

```python
# which target near states still have a7>0 under H4?
aH=policy_act(WH,Otg.reshape(-1,64))[:,7].reshape(20,500)
near=(D_tg<0.06)&(Otg[...,6]<0.3)&(Otg[...,13]<1.3)
pos=near&(aH>0)
print('target near states with a7>0 under H4: n=%d of %d ; mean dist %.3f, dz %.3f, dy %.3f, handle %.2f, grip %.3f, t median %d'%(pos.sum(),near.sum(),D_tg[pos].mean(),Otg[pos][:,12].mean(),Otg[pos][:,11].mean(),Otg[pos][:,13].mean(),Otg[pos][:,60].mean(),np.median(np.where(pos)[1])))
print('   vs all target near: dist %.3f, dz %.3f, dy %.3f, handle %.2f, grip %.3f'%(D_tg[near].mean(),Otg[near][:,12].mean(),Otg[near][:,11].mean(),Otg[near][:,13].mean(),Otg[near][:,60].mean()))
print('   per-episode counts:', [int(pos[e].sum()) for e in range(20)])
# gripper model fit on free-space training data t=0..45 (before contact): c integrates sign(a7) with speed s; target q* = 0.02*(1-c); q <- q + lam*(q*-q)
def sim_gripper(a7seq, s, lam, q0, c0):
    c=c0; q=q0; out=[]
    for a in a7seq:
        c=np.clip(c+s*np.sign(a),-1,1); qs=0.02*(1-c); q=q+lam*(qs-q); out.append(q)
    return np.array(out)
best=None
for s in (0.05,0.1,0.2,0.3,0.5,1.0):
    for lam in (0.1,0.2,0.3,0.5,0.8):
        err=0
        for e in range(100):
            T=min(45, int(np.argmax(D_tr[e]<0.05)) if (D_tr[e]<0.05).any() else 45)
            pred=sim_gripper(Atr[e,:T,7],s,lam,Otr[e,0,60],0.0); err+=np.abs(pred-Otr[e,1:T+1,60]).mean()
        err/=100
        if best is None or err<best[0]: best=(err,s,lam)
print('gripper model fit: mean abs err %.4f m with speed %.2f, lag %.2f'%best)
s,lam=best[1],best[2]
e=2; T=50; print('ep2 train actual grip t=30..50:', Otr[e,30:51:4,60].round(3)); print('ep2 model           :', sim_gripper(Atr[e,:T,7],s,lam,Otr[e,0,60],0.0)[29:50:4].round(3))
```