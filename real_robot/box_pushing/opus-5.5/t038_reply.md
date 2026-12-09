HYPOTHESIS: The main cause is the target controller's ±0.15 per-component base velocity cap (half the trained range), which distorts and slows the policy's walking. Together with the real Spot's slower response (vy lag 0.5 s vs 0.14 s) it produces warped and overshooting manoeuvres; the box also turns about 35% more per metre in the target (138 vs 103 °/m median), consistent with off-direction pushes.

The rotation-per-translation comparison shows a moderate target excess, not a dramatically different box, so I attribute it mostly to the pushing pattern and not to a fundamentally different object. Fix A (uniform half-scaling of the velocity outputs, with last_action compensation) turns the target into a time-scaled copy of training. In that frame the vx and wz lags (0.145 s and 0.095 s equivalent) match training (0.12 s and 0.105 s), and only vy stays longer (0.25 s vs 0.14 s). Since the base can never exceed 0.15, I want a realistic ceiling for what any fix can achieve within 60 s. Under perfect time-scaling, a rollout that succeeds in t seconds in training would take about 2t in the target, so the ceiling is the fraction of training rollouts succeeding within 30 s. I will compute this for all 100 training rollouts and for the 16 matched ones, and compare with the observed 3/16. If the ceiling is well above 19%, the fix has real headroom; if it is close, much of the target failure is plain speed and only path fidelity can be improved.

```python
stt=tr['success_time']; ok=tr['success'].astype(bool)
for lim in [20,30,40,60]:
    print('train success within %d s: all100 %.2f   matched16 %.2f'%(lim, np.mean(ok & (stt<=lim)), np.mean(ok[:16] & (stt[:16]<=lim))))
print('matched16 train success times', np.round(stt[:16],1))
print('target success times', np.round(tg['success_time'],1))
# what fraction of training time-to-success is spent before first near_box, before moving, etc.
pf=tr['phase_first_step']; m=ok
print('train (successful): median time to near %.1f, to moving %.1f, to at_goal %.1f, to success %.1f s'%(np.median(pf[m,0])*0.02, np.median(pf[m,1])*0.02, np.median(pf[m,2])*0.02, np.median(pf[m,3])*0.02))
```