HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers capped at ~0.04 m/s, about 1.8x slower). The policy reads robot0's finger velocity both to time the lift and during the approach, so the slower fingers distort the approach height and the lift timing, giving off-centre grasps that later slip or are pulled off.

Seeds 73 and 79 show the same pattern. While robot0's fingers are still closing (gap 0.052 → 0.024), the original policy already lifts robot0 at +0.5 to +1.05 mm/step. Candidate A brings this to about -0.96 to +0.33, which removes much of the premature rise. In seed 73 the damage is earlier: robot0 stops its descent about 5-8 mm too high (handle offset -0.010 vs -0.002 in training) while its fingers are closing. Candidate A barely changes held-pot actions (mean max change 0.02). It does change approach and grasp actions noticeably (mean 0.19-0.21, p95 0.6-0.8), in both environments, because robot0's fingers move during approach too. The real question is whether A makes the target behaviour more training-like. Matched episodes give a clean test. In steps 1-15 the arm states of target and training are nearly identical, and they differ mainly in robot0's finger motion. If the recalibration is right, the target actions computed under A should sit closer to the recorded training actions than the original target actions do. I will also check k = 1.5, 2.2 and 2.6, to see where the agreement peaks.

```python
def early_match(Wx, T=(1,16)):
    errs=[]
    for i,s in enumerate(seeds):
        a_t = policy_act(Wx, tg['obs'][i,T[0]:T[1]])
        a_r = tr['actions'][s,T[0]:T[1]]
        errs.append(np.abs(a_t-a_r).mean(0))
    errs=np.array(errs).mean(0)
    return errs[:7].mean(), errs[7], errs[8:15].mean(), errs[15]
print('recorded target actions vs train actions:', end=' ')
e=[np.abs(tg['actions'][i,1:16]-tr['actions'][s,1:16]).mean(0) for i,s in enumerate(seeds)]; e=np.mean(e,0); print(e[:7].mean().round(4), e[7].round(4), e[8:15].mean().round(4), e[15].round(4))
for k in [1.0,1.5,1.8,2.2,2.6]:
    Wk=scale_inputs(Worig,[67,68],k)
    for T in [(1,8),(1,16),(16,30)]:
        r=early_match(Wk,T); print(f'k {k}: steps {T} r0arm {r[0]:.4f} a7 {r[1]:.4f} r1arm {r[2]:.4f} a15 {r[3]:.4f}')
```