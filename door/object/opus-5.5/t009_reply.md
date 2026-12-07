HYPOTHESIS: The target handle has a return spring (a restoring torque toward 0 that training lacks or has much more weakly). The handle resists more as it turns, the policy's contact slips, and once released the handle snaps back, so the latch is never fully freed while the door is pulled.

During turning the policy actually pushes less hard in the target (smaller, rarely saturated joint actions: j1 mean 0.68 vs 0.93, j3 0.25 vs 0.85 at handle 0.5–1.0 rad). Joint motion per unit of action is similar in both environments. So "the robot can't push harder" is not the limit; the policy chooses weaker actions in the target states. I'll now characterise the handle's free motion in the target by printing release events: step-by-step handle angle while the gripper is away. That gives the shape of the restoring law (constant, proportional to angle, or damped spring). If the return velocity scales with angle, it is a spring with reference ~0; a constant rate would instead suggest gravity or friction.

```python
d_tg = np.linalg.norm(O_tg[...,10:13],axis=-1)
for e in range(20):
    hq = O_tg[e,:,13]
    # find release events: d>0.055 and hq>0.3 and hq decreasing
    idx = np.where((d_tg[e]>0.055)&(hq>0.3))[0]
    if len(idx):
        t0 = idx[0]
        seg = range(max(t0-3,0), min(t0+15,499))
        print(e, 't0',t0, 'hq', [round(float(hq[t]),3) for t in seg])
        print('    d ', [round(float(d_tg[e,t]),3) for t in seg])
        print('    g ', [round(float(O_tg[e,t,60]),3) for t in seg], 'hinge', round(float(O_tg[e,t0,6]),3))
```