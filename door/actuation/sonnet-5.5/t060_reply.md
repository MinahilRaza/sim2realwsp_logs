HYPOTHESIS: With about 0.56× the training stiffness and a 2-step action delay, the target arm cannot push the handle hard enough past about 1.1 rad on low-yaw doors; the handle jams first, and the arm then creeps in its redundant joints into a pull-looking posture, which makes the policy's push fade.

The ablation showed the push/pull switch is distributed over about 100 units, so I'm not yet sure that gating by handle angle would help. If the handle plateaus while j1 is still pushing, the cause is physical force and latch geometry, and the fix has to raise the push force instead. If the plateau only comes after j1 fades, the phase-switch story holds. I'm resending the time-course check. It prints h, hinge, q1, dq1, the pre-clip j0–j3 outputs, the finger positions and h2e around the plateau. It also reports when h stops moving and what j1 is commanding at that moment.

```python
for e in [2, 5, 13]:
    o = tg['obs'][e]; P_ = np.asarray(policy_forward(Wc, o)[5])
    print(f'=== target ep {e} (yaw {yaw_of(o[0]):.3f})')
    print('  t    h     hinge  q1     dq1    pre j0   j1    j2    j3    j5    j6   |h2e|  fingers')
    for t in list(range(180, 330, 8)):
        print(f' {t:3d} {o[t,13]:.3f} {o[t,6]:.3f} {o[t,15]:.3f} {o[t,36]:+.3f}   {P_[t,0]:+.2f} {P_[t,1]:+.2f} {P_[t,2]:+.2f} {P_[t,3]:+.2f} {P_[t,5]:+.2f} {P_[t,6]:+.2f}  {np.linalg.norm(o[t,10:13]):.3f}  {o[t,60]:+.3f} {o[t,61]:+.3f}')
# when exactly does h stop moving relative to the policy's j1 push?
print()
for e in fails2:
    o = tg['obs'][e]; P_ = np.asarray(policy_forward(Wc, o)[5])
    h = o[:,13]
    t_stop = np.argmax(h > h[-1]-0.02)           # first time h within 0.02 of its final value
    print(f'ep {e:2d}: t(h within .02 of final {h[-1]:.3f}) = {t_stop:3d}; pre-clip j1 at t_stop {P_[t_stop,1]:+.2f}, mean j1 over t_stop..t_stop+20 {P_[t_stop:t_stop+20,1].mean():+.2f}, '
          f'q1 {o[t_stop,15]:.2f} -> {o[-1,15]:.2f}; mean |dq| t_stop..+20 {np.abs(o[t_stop:t_stop+20,35:42]).mean():.3f}')
```