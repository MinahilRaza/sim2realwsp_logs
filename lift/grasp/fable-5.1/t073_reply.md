HYPOTHESIS: The target's rigid contacts break the sloppy learned grasps (pop-outs, wedges, deadlocks, slow slip); the saved edit (half-gain tilt reading, symmetric finger reading, 2 cm lower eef_z reading) unfreezes the stuck states and lifts in asymmetric holds while leaving clean episodes' actions essentially unchanged.

The final table is reassuring: none of the 17 clean target episodes has any step changed by >0.3, the approach is untouched (0.0% >0.3, 0.0% gripper flips), and the stuck episodes get the intended upward/toward-cube commands. Two residual items to confirm before I write the final notes: (1) the ep1 hold gripper-sign fraction drops from 0.83 to 0.74 — I need to see whether these flips are chatter-level (|a7| ≈ 0) or substantive and where in the hold they occur, because ep1 is the lowest-margin episode; (2) the "lift" phase in the target shows 35% of steps changed >0.3, which I expect to come entirely from ep18's late lift window inside its stuck phase. If the ep1 flips are chatter (|a7| < 0.05) and the lift-phase changes are ep18-only, the edit stands as is.

```python
o=otg[1]; a0=policy_act(Worig,o); a1=policy_act(W,o); hold=o[:,2]>0.84
fl=np.where(hold&(np.sign(a0[:,7])!=np.sign(a1[:,7])))[0]
print("ep1 hold flips: n=%d at t=%s"%(len(fl),fl[:40])); print("   |a7 orig| at flips: median %.3f max %.3f ; a7 new at flips mean %+.3f"%(np.median(np.abs(a0[fl,7])),np.abs(a0[fl,7]).max(),a1[fl,7].mean()))
print("   ep1 hold a7 mean orig %+.3f new %+.3f ; late window t359-500 f>0 orig %.2f new %.2f"%(a0[hold,7].mean(),a1[hold,7].mean(),(a0[359:,7]>0).mean(),(a1[359:,7]>0).mean()))
# which edit causes ep1 flips? evaluate nested sets on flipped steps
for nm,Wx in [("A' only",tilt_scaled(0.5) if False else None)]: pass
WAp={n:load_original(n) for n in NAMES}; W0p=load_original('W0').copy(); W0p[:,3:5]*=0.5; WAp['W0']=W0p
WApB=dict(WAp); W0pB,b0pB=symmetrise_pair(W0p,load_original('b0'),56,57); WApB['W0']=W0pB; WApB['b0']=b0pB
for nm,Wx in [("orig",Worig),("A'",WAp),("A'+B",WApB),("A'+B+C",W)]:
    a=policy_act(Wx,o); print("   %-7s ep1 hold f>0 %.2f mean a7 %+.3f"%(nm,(a[hold,7]>0).mean(),a[hold,7].mean()))
# ep3 similarly
o3=otg[3]; h3=o3[:,2]>0.84
for nm,Wx in [("orig",Worig),("A'+B+C",W)]:
    a=policy_act(Wx,o3); print("   %-7s ep3 hold f>0 %.2f mean a7 %+.3f"%(nm,(a[h3,7]>0).mean(),a[h3,7].mean()))
# lift-phase changes in target: per episode
for e in range(20):
    s=grasp_stats(otg,atg,e); fl_=s['first_lift']
    if fl_<0: continue
    o=otg[e,fl_-5:fl_+15]; d=np.abs(policy_act(W,o)-policy_act(Worig,o)).max(1)
    if (d>0.3).any(): print("   ep%d lift window t%d-%d: %d steps >0.3"%(e,fl_-5,fl_+15,(d>0.3).sum()))
```