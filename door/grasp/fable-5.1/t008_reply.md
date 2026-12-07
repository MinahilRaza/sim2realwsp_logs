HYPOTHESIS: unknown (in failing target episodes the gripper never closes on the handle: it stays half-open or fully open at ~3.5 cm from the handle, so the handle/grasp interaction differs—e.g. handle geometry, friction or stiffness)

In target ep 5 the arm freezes at 3.5 cm from the handle with the fingers half open (0.019) and eef_z constant; in ep 14 the fingers close fully (0.040 = nothing between them) while the handle only creeps; in ep 7 the fingers are fully open (0.000) for 40 steps where the training twin had already gripped. So the grasp phase is what breaks. I will now find the first substantive observation divergence (>5 mm or >0.05 rad) per episode and the field, and look at the gripper actions around that time, to see whether the handle responds differently to the fingers (e.g. the fingers get stopped at a different opening, implying a thicker handle or different friction) or whether the policy itself opens the gripper in response to some observation.

```python
for e in range(20):
    o1,o2,a1,a2 = tr['obs'][e], tg['obs'][e], tr['actions'][e], tg['actions'][e]
    d = np.abs(o2-o1)
    big = (d[:,:14]>0.005).any(1) | (d[:,14:21]>0.02).any(1) | (d[:,60:62]>0.005).any(1)
    t = np.argmax(big) if big.any() else -1
    f = [k for k,s in OBS_FIELDS.items() if (d[t,s]>0.005).any()] if t>=0 else []
    print(e, 't=',t, f[:5], 'grip tr/tg', np.round(o1[t,60],4), np.round(o2[t,60],4), 'grip act tr/tg', np.round(a1[t-1,7],2), np.round(a2[t-1,7],2), 'dist', np.round(np.linalg.norm(o1[t,10:13]),3), np.round(np.linalg.norm(o2[t,10:13]),3))
```