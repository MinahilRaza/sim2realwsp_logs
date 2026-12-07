HYPOTHESIS: the softer, delayed arm shifts the inputs the network uses to time the grasp: velocity and acceleration are much smaller than in training, and the network reads them as part of its closing decision. That makes it start closing at a different gripper-to-cube distance and then switch to lift prematurely.

In the episode-2 detail, training descends at 2.4 mm/step and closes at dist 0.026 (a7 ramps within 4 steps). The target descends at only 1.5–1.9 mm/step, begins closing at dist 0.034 with a7 only slightly positive, and the arm decelerates before the finger is closed. To test which inputs cause this, I'll compare a7 as a function of distance in the approach phase for train vs target, and run counterfactual forward passes on target states, rescaling the velocity and acceleration groups and looking at a7 and the key arm actions.

```python
# approach-phase states: finger open (>0.0385), t<200, bin by dist
def collect(O,A,E):
    d=np.linalg.norm(O[:E,:,7:10],axis=2); fo=O[:E,:,56]
    m=(fo>0.0385)&(np.arange(500)[None,:]<250)
    return O[:E][m], A[:E][m], d[m]
Otr_a,Atr_a,dtr_a=collect(O_tr,A_tr,100); Otg_a,Atg_a,dtg_a=collect(O_tg,A_tg,20)
print("a7 vs dist in approach phase (finger open): mean a7, mean joint-0..6 speed (|qd|), mean dz")
bins=[0.02,0.03,0.04,0.05,0.07,0.1]
for lo,hi in zip(bins[:-1],bins[1:]):
    for nm,O,A,d in (("train",Otr_a,Atr_a,dtr_a),("target",Otg_a,Atg_a,dtg_a)):
        m=(d>=lo)&(d<hi)
        if m.sum()>0: print(f"dist[{lo:.2f},{hi:.2f}) {nm:6s} n={m.sum():5d} a7={A[m,7].mean():+.2f} P(a7>0)={np.mean(A[m,7]>0):.2f} |qd|={np.abs(O[m,31:38]).mean():.3f} |acc|={np.abs(O[m,38:45]).mean():.3f} a1={A[m,1].mean():+.2f} a3={A[m,3].mean():+.2f}")
# counterfactual scaling on target approach states
sel=(dtg_a>0.02)&(dtg_a<0.06)
Os=Otg_a[sel]; base=act(Wd,Os)
print("\nCounterfactuals on target approach states (n=%d), dist 2-6cm:"%sel.sum(), "base mean a7 %.2f P(a7>0) %.2f"%(base[:,7].mean(), (base[:,7]>0).mean()))
for nm,f in (("vel x1.5",lambda o:(o.__setitem__(slice(31,38),o[:,31:38]*1.5),o)[1]),
             ("vel x2",lambda o:(o.__setitem__(slice(31,38),o[:,31:38]*2.0),o)[1]),
             ("acc x2.4",lambda o:(o.__setitem__(slice(38,45),o[:,38:45]*2.4),o)[1]),
             ("vel x1.5 + acc x2.4",lambda o:(o.__setitem__(slice(31,45),o[:,31:45]*np.r_[[1.5]*7,[2.4]*7]),o)[1]),
             ("acc->0",lambda o:(o.__setitem__(slice(38,45),0*o[:,38:45]),o)[1]),
             ("vel->0",lambda o:(o.__setitem__(slice(31,38),0*o[:,31:38]),o)[1])):
    o2=f(Os.copy()); a2=act(Wd,o2)
    print(f"{nm:20s} mean a7 {a2[:,7].mean():+.2f} P(a7>0) {(a2[:,7]>0).mean():.2f} | mean d(arm action) {np.round((a2[:,:7]-base[:,:7]).mean(0),2)} | mean|d| {np.abs(a2[:,:7]-base[:,:7]).mean():.3f}")
```