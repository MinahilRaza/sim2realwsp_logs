HYPOTHESIS: The constant +1 cm world-x offset of the target's handle_pos sensor is the main cause of failure (approach collision stall and a degraded turning posture). The 3 mm white noise is a secondary, zero-mean perturbation; it matters mostly through the sign-driven gripper command.

The matched-time comparison at t<16 is weak evidence. The trajectories diverge by up to 0.011 rad within 15 steps, and early actions are dominated by saturated or noise-sensitive outputs. Fix A turns the signed systematic gap on a[3] from +0.069 to −0.046, which doesn't decide anything. The gripper data shows the finger position responds to sign(a[7]), not its size (mean dg is about +0.0003 for any negative a[7], down to −0.1). So noise flipping a[7] around 0 can matter. A cleaner offline check uses the known true handle position before contact (hinge = handle = 0, matched training episode), which gives noise- and bias-free target observations. The ideal is the original policy on clean observations. I'll split the error of (i) the original policy on raw target observations and (ii) Fix A on raw target observations into a systematic part (mean over noise) and a noise part. For Fix A the systematic part should be about 0, leaving only zero-mean noise. I'll also count a[7] sign flips relative to the clean decision.

```python
pre_masks=[]; A_clean=[];A_orig=[];A_fix=[]
for i in range(20):
    o=o_tg[i]; m=(np.abs(o[:,13])<0.02)&(np.abs(o[:,6])<0.005); m[60:]=False  # pre-contact approach states
    oc=clean_obs(o[m],i)
    A_clean.append(policy_act(W,oc)); A_orig.append(policy_act(W,o[m])); A_fix.append(policy_act(WA,o[m]))
A_clean=np.concatenate(A_clean);A_orig=np.concatenate(A_orig);A_fix=np.concatenate(A_fix)
print('n states',len(A_clean))
for nm,Ax in [('orig(raw)',A_orig),('FixA(raw)',A_fix)]:
    d=Ax-A_clean
    print(nm,'systematic(mean) ',d.mean(0).round(3),'\n          rms        ',np.sqrt((d**2).mean(0)).round(3),
          '\n          a7 sign flips vs clean: %.3f'%(np.sign(Ax[:,7])!=np.sign(A_clean[:,7])).mean())
# x-direction eef drift implied by systematic part (per step, mm)
for nm,Ax in [('orig',A_orig),('FixA',A_fix)]:
    d=(Ax-A_clean)[:,:7].mean(0)*g_ss; print(nm,'implied steady eef drift per step (mm):',(J@d*1000).round(3))
```