The switch is distributed. 108 of the 256 layer-0 units shift by more than 0.5 between the stalled frames and the matched push-phase frames. Ablating the top 20 units restores j1 to +0.92, and the top 40 give +1.45. I haven't yet checked what actually stops the handle at 1.09. If the arm is still pushing with j1 positive while h plateaus, the stall is a physical force or latch limit and gating the phase switch would not fix it. If h plateaus only after the policy has stopped pushing, gating would help. I'll look at the time course in the failing episodes around the plateau: h, hinge, the pre-clip j0–j3 outputs, q1, j1 velocity and the finger positions.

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