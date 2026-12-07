HYPOTHESIS: robot0's gripper command ramp in the target runs at about half speed (r = 0.111 against 0.211), so its fingers reach the handle about 7 steps after the policy's state-driven lift/pull begins. A lead (close earlier) is the right compensation but must be restricted to the final approach.

Sixteen of the 100 initial states close too early under δ = 0.5. In episode 0 the a[7] pre-activation hovers between -0.5 and 0 from about step 16 to the onset at 40, a long plateau while the arm is near the handle but not yet settled. The printout broke on a missing axis argument, so I will rerun it. I want to see whether d0, arm speed or the distance to the final grasp position separates the plateau from the final approach. If no clean observable gate exists, an output-side lead is not workable, and I should turn to the "wait" side (make the arm schedule wait for robot0's grasp) or to a smaller, safe lead combined with it.

```python
for e,tc in bad[:5]:
    o=tr['obs'][e]; pa=preact(W,o[:tc+3])[:,7]
    jv=np.linalg.norm(o[:tc+3,40:47],axis=1); d0_=np.linalg.norm(o[:tc+3,13:16],axis=1); dfin=np.linalg.norm(o[:tc+3,54:57]-o[tc,54:57],axis=1)
    print('ep',e,'tc',tc, 'steps', list(range(4,tc+3,3)))
    print('  pa7 ', np.round(pa[4:tc+3:3],2)); print('  d0  ', np.round(d0_[4:tc+3:3],3)); print('  |jv|', np.round(jv[4:tc+3:3],2)); print('  dfin', np.round(dfin[4:tc+3:3],3))
```