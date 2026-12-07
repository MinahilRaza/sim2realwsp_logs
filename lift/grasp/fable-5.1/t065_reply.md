HYPOTHESIS: The target's rigid contacts break the sloppy learned grasps (pop-outs, wedges, deadlocks, slow slip), and my Edit A, by deleting the cube-tilt input entirely, also deletes a useful learned response: in training holds the policy squeezes harder when the held cube tilts (a7>0 in 100% of tilted hold steps), which in the target is exactly what keeps slipping, pitching cubes (ep1: 14° tilt in the late hold) from falling.

Attribution shows the ep1 late-hold gripper weakening is caused by Edit A (orig a7 frac>0 1.00 → A 0.55; B and C change nothing there), while the lift-phase changes are small per edit (mean |Δa| 0.02–0.035) and C adds the intended extra lift (+0.1 mm/step). Zeroing the tilt columns is therefore too blunt: the deadlock problem is saturation by 7–8σ inputs (cube on its side, quat x/y ≈ ±0.7), not the tilt cue itself. I will instead test scaling W0[:,3:5] by s ∈ {1, 0.5, 0.3, 0.2, 0.1, 0} (on top of B+C), looking for a value that still unfreezes the side-lying deadlocks (train ep22/57/65/89 and target ep15: arm commands should become non-zero with upward/opening tendency) while preserving the squeeze response to moderate tilts (ep1/ep2/ep19 late holds and training holds with tilt >10°: a7 sign fraction close to the original). A scale that satisfies both would replace A; if the two requirements conflict completely I will have to weigh the rarer deadlock against the hold robustness.

```python
def tilt_scaled(s):
    Wn=dict(W); W0n=load('W0').copy(); W0orig=load_original('W0')
    W0n[:,3]=s*W0orig[:,3]; W0n[:,4]=s*W0orig[:,4]; Wn['W0']=W0n; return Wn
dead=[("tr22",otr[22,303:500]),("tr57",otr[57,192:500]),("tr65",otr[65,187:500]),("tr89",otr[89,306:500]),("tg15",otg[15,200:500])]
holds=[("tg1",otg[1,359:500]),("tg2",otg[2,377:500]),("tg19",otg[19,297:500])]
Hq_t=Hq[tl>10]
a_ref_hold=policy_act(Worig,Hq_t)
for s in [1.0,0.5,0.3,0.2,0.1,0.0]:
    Wx=tilt_scaled(s)
    out=[]
    for nm,o in dead:
        a=policy_act(Wx,o); out.append("%s |arm| %.2f dz %+.2f a7 %+.2f"%(nm,np.abs(a[:,:7]).mean(),deef(a)[:,2].mean(),a[:,7].mean()))
    hv=[]
    for nm,o in holds:
        a=policy_act(Wx,o); hv.append("%s a7 %+.2f f>0 %.2f"%(nm,a[:,7].mean(),(a[:,7]>0).mean()))
    a=policy_act(Wx,Hq_t)
    print("s=%.1f || "%s+" | ".join(out)); print("       holds: "+" | ".join(hv)+" | TRAIN tilt>10: a7 %+.2f f>0 %.2f (orig %+.2f %.2f)"%(a[:,7].mean(),(a[:,7]>0).mean(),a_ref_hold[:,7].mean(),(a_ref_hold[:,7]>0).mean()))
print("quat x,y norm mean/std:",mean[3:5],std[3:5]," side-lying quat x,y in tg15:",np.round(otg[15,300,3:5],3)," tr22:",np.round(otr[22,400,3:5],3))
```