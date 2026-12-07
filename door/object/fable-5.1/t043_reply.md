HYPOTHESIS: The target handle resists turning more (stiffer/heavier handle joint): the policy turns it at a normal rate up to ~0.8 rad, but then the end-effector slides off the lever (handle_to_eef grows from 0.02 to 0.05 m) and the handle springs back, so the latch never releases.

Matched episode 2 shows identical observations until contact (t≈43), then the handle turns similarly to ~0.8 rad (t≈120 in both), but in the target the eef drifts away (dist 0.027→0.054 m, mostly in z and y) and the gripper fingers end up more closed (0.012 vs 0.040), after which the handle falls back to 0.05 rad. In training the eef stays ≈0.023 m from the handle with joint commands 0,1,3 saturated at +1 until the handle reaches π/2 and the door swings open by pushing. So the failure mechanism is loss of contact during the second half of the turn. Now I check the fine time series (handle angle, eef offset components, gripper qpos/action, eef position) in the contact window across all 20 matched pairs, and measure the handle's free return rate (spring/damping signature) when the eef is not touching it, to distinguish a stiffer spring from a change in the gripper or friction. Confirmation: the handle turning rate per unit eef displacement is lower in target and the free return is faster/slower; refutation: the eef pushes identically but the gripper fingers behave differently.

```python
i=2
print('step | TR: handle dist dx dy dz grip a7 eefz || TG: handle dist dx dy dz grip a7 eefz')
for t in range(40,170,5):
    o1,o2=Otr[i,t],Otg[i,t]
    print(f'{t:3d} | {o1[13]:5.2f} {np.linalg.norm(o1[10:13]):.3f} {o1[10]:+.3f} {o1[11]:+.3f} {o1[12]:+.3f} {o1[60]:.3f} {Atr[i,t,7]:+.2f} {o1[51]:.3f} || {o2[13]:5.2f} {np.linalg.norm(o2[10:13]):.3f} {o2[10]:+.3f} {o2[11]:+.3f} {o2[12]:+.3f} {o2[60]:.3f} {Atg[i,t,7]:+.2f} {o2[51]:.3f}')
# free handle return: find segments where handle decreasing and dist>0.04
def return_rate(O):
    rates=[]
    for e in range(O.shape[0]):
        h=O[e,:,13]; d=np.linalg.norm(O[e,:,10:13],axis=1)
        dh=np.diff(h)
        m=(dh<-0.005)&(d[1:]>0.045)&(h[1:]>0.1)
        if m.sum()>3: rates.append((e, m.sum(), np.median(dh[m]/0.05), np.median(h[1:][m])))
    return rates
print('TR free return (ep, n, rad/s, median h):', return_rate(Otr[:20]))
print('TG free return:', return_rate(Otg))
```