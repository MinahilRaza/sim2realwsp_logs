HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's close is anticipatory: it is timed during the dive for the training carton's top height, so on the shorter carton the fingers close at or above its tapered top. A grasp succeeds only when the policy's retry or contact reflex re-closes lower.

The phase distributions rule out a global gripper-bias edit. The anticipatory onset sits at a median 0.30 (p95 1.66), but holding during lift also dips low (p5 0.57), and release over the compartment is intentionally near 0 (carry median -0.17). A uniform shift of -1.5 would make the policy drop the carton during lift in a sizeable fraction of steps. Before designing a targeted edit, I need the physics of where the hand ends up when the close is not anticipated. I'll print per-step detail for target seeds 12 and 9 (first close on air at dz 0.08-0.09, then success) and 4 (first close on air, then the carton was knocked over). I want to see how deep the hand goes, what stops it, and when the second close fires. If the re-close consistently happens when the hand is blocked ~3 cm below the top, the contact-triggered close is a reliable carton-height-invariant mechanism to lean on.

```python
for s,(t0,t1) in [(12,(52,80)),(9,(56,86)),(4,(88,135))]:
    i = list(seeds).index(s)
    d = detail(otg,i,t0,t1)
    d['dz']=np.round(otg[i,t0:t1,O['eef_pos']][:,2]-otg[i,t0:t1,O['milk_pos']][:,2],3)
    d['ph']=[''.join(str(int(x)) for x in tg['phases'][i,t]) for t in range(t0,t1)]
    print('target seed',s); print(d.iloc[::2].to_string(index=False))
```