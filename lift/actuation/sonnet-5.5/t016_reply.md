HYPOTHESIS: the target's lower joint velocity and acceleration (softer arm, delayed commands) shift the network's closing and lift decisions; as a result it begins closing a few mm farther from the cube and then stops descending too soon, so the final grasp is higher on the cube.

My last cell had an indexing bug in the counterfactual (the slice was on the wrong axis). The a7-vs-distance table shows the closing rule itself is similar in both environments (a7 about −0.4 at 3–4 cm), with only a modest tendency to close earlier in the target. I'll rerun the counterfactuals correctly: scaling velocity and acceleration, and zeroing them, on target approach states.

```python
def mod(o, sl, fac):
    o=o.copy(); o[:,sl]=o[:,sl]*fac; return o
sel=(dtg_a>0.02)&(dtg_a<0.06); Os=Otg_a[sel]; base=act(Wd,Os)
print("n",sel.sum(),"base mean a7 %.2f P(a7>0) %.2f"%(base[:,7].mean(),(base[:,7]>0).mean()), "base mean arm act",base[:,:7].mean(0).round(2))
tests={"vel x1.5":[(slice(31,38),1.5)],"vel x2":[(slice(31,38),2.0)],"acc x2.4":[(slice(38,45),2.4)],
       "vel x1.5 + acc x2.4":[(slice(31,38),1.5),(slice(38,45),2.4)],"acc->0":[(slice(38,45),0.0)],"vel->0":[(slice(31,38),0.0)],
       "gripper_qvel x0":[(slice(58,60),0.0)]}
for nm,L in tests.items():
    o2=Os.copy()
    for sl,f in L: o2=mod(o2,sl,f)
    a2=act(Wd,o2)
    print(f"{nm:22s} a7 {a2[:,7].mean():+.2f} P>0 {(a2[:,7]>0).mean():.2f} | d arm act mean {np.round((a2[:,:7]-base[:,:7]).mean(0),2)} mean|d| {np.abs(a2[:,:7]-base[:,:7]).mean():.3f}")
# what do target states look like vs train in the same dist band for vel/acc (normalised)? ratio of std
m_tr=(dtr_a>0.02)&(dtr_a<0.06); m_tg=sel
print("normalised vel   mean |x|: train",np.abs((Otr_a[m_tr][:,31:38]-mu[31:38])/sd[31:38]).mean().round(3),"target",np.abs((Os[:,31:38]-mu[31:38])/sd[31:38]).mean().round(3))
print("normalised acc   mean |x|: train",np.abs((Otr_a[m_tr][:,38:45]-mu[38:45])/sd[38:45]).mean().round(3),"target",np.abs((Os[:,38:45]-mu[38:45])/sd[38:45]).mean().round(3))
print("per-joint mean qd train",Otr_a[m_tr][:,31:38].mean(0).round(3),"target",Os[:,31:38].mean(0).round(3))
print("per-joint mean acc train",Otr_a[m_tr][:,38:45].mean(0).round(3),"target",Os[:,38:45].mean(0).round(3))
```