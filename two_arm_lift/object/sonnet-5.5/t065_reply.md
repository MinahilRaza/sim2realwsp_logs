HYPOTHESIS: The 1.2x larger target pot raises the handle bar by 2.8 cm (obstacle geometry relative to the bar is otherwise unchanged), but the arm-height set point the policy regulates toward stays at its trained absolute value. In the target the arm is therefore still pressing down hard when its fingers reach the bar or rim, gets pinned there by friction, and later holds the pot 2.8 cm too low.

Run 64 showed perceiving the arm configuration 2.8 cm lower raises the modelled target heights at step 40 by 1.5-1.9 cm but not at step 20. The first descent is feedforward, and the set point acts later. That alone looked insufficient, but the model has no contact.

The key observation: relative to the bar, the handle loop and rim geometry is identical in both environments. Yet run 45 found arms crossing at the same radial offsets got stuck 59% of the time in target vs 17% in training. What differs is how hard the arm is still pushing down when it meets the bar. In training the set point coincides with bar height, so contact is gentle and horizontal feedback can slide the gripper over. In the target it is 2.8 cm below, so the arm presses down.

I can test this directly on recorded observations without the model. Compare the commanded downward drive in recorded target "stuck on bar" states with training states in the same handle-relative zone. Then check whether the size-matched joint-configuration perception shift brings the target drive down to training levels. Confirmation would be a clearly stronger downward command in the target states that the shift largely removes.

```python
def zone_mask(D, d0, d1, r, t0=10, t1=200):
    d = d0 if r==0 else d1
    rad = d[...,1] if r==0 else -d[...,1]; z = d[...,2]
    pre = np.cumsum(D['phases'][...,2+r],1)==0      # before first grasp
    tt = np.zeros_like(pre); tt[:,t0:t1]=True
    return (z>0.012)&(z<0.035)&(rad<-0.02)&pre&tt
for r in (0,1):
    for nm,D,d0,d1 in [('TRAIN',tr,d0r,d1r),('TARGET',tg,d0t,d1t)]:
        m = zone_mask(D,d0,d1,r); O_ = D['obs'][m]
        if len(O_)==0: print(nm,'robot',r,'no states'); continue
        c = cmd_world(O_, Wc)[r]
        line = f'robot{r} {nm:6s} zone states {len(O_):5d}: cmd z orig {c[:,2].mean():+.4f}'
        if nm=='TARGET':
            for k in [0.014, 0.028, 0.042]:
                c2 = cmd_world(perceive_parts(O_, k, ('q','eef')), Wc)[r]
                line += f' | perceive-q {k:.3f}: {c2[:,2].mean():+.4f}'
        # actual eef z velocity in zone (m/step), from recorded next-step
        print(line)
```