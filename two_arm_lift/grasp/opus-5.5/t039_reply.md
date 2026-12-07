HYPOTHESIS: robot0's gripper command ramp in the target runs at about half speed (r = 0.111 against 0.211), so its fingers reach the handle about 7 steps after the policy's state-driven lift/pull begins. A lead (close earlier) is the right kind of compensation, but it must be restricted to the final approach.

The full-approach gripper loop rules out the uniform bias. With δ = 0.5 and the target ramp, the gripper is predicted to have closed before arrival in at least 10% of the 100 initial states (p10 gap at the onset 0.0085), and 46% arrive with a gap below 0.06. With δ = 0.7 it is 79%. The earlier windowed check missed this because it started from a fully open gripper 12 steps before the onset. Only δ ≈ 0.3 stays fairly safe (13% below 0.06), and it gives only about 2 steps of lead. I need to know what separates the harmful early closures (plateaus where the a[7] pre-activation hovers between -0.6 and 0 for many steps) from the intended final-approach crossing. For the episodes where δ = 0.5 closes early, I will print the pre-activation together with d0, robot0's joint speed norm and its distance to the final grasp position, to see which observable signal could gate the lead.

```python
bad=[]
Wd=edit_bias7(W,0.5)
for e in range(100):
    o=tr['obs'][e]; tc=close_onset(W,o)
    if tc<14: continue
    g=full_loop_gap(Wd,o,0.111,0.263,tc)
    if g[tc]<0.04: bad.append((e,tc))
print('early-closing episodes (delta .5, target ramp):', bad)
for e,tc in bad[:4]:
    o=tr['obs'][e]; pa=preact(W,o[:tc+3])[:,7]
    jv=np.linalg.norm(o[:tc+3,40:47],axis=1); d0=np.linalg.norm(o[:tc+3,13:16]); dfin=np.linalg.norm(o[:tc+3,54:57]-o[tc,54:57],axis=1)
    print('ep',e,'tc',tc)
    print('  pa7 ', np.round(pa[4:tc+3:2],2)); print('  d0  ', np.round(d0[4:tc+3:2],3)); print('  |jv|', np.round(jv[4:tc+3:2],2)); print('  dist to final', np.round(dfin[4:tc+3:2],3))
```