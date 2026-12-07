HYPOTHESIS: The network's lift trigger is mainly a "robot0 fingers have stopped" detector on the finger-velocity input plus arm/time cues; the half-speed target gripper makes slowly closing fingers read as stopped, so the lift starts before contact; amplifying the perceived robot0 finger velocity recalibrates the detector (k=2 reproduces training-like perception in the target; k≈2.5-3 adds margin against the time cue).

The integrated pre-contact lift command makes the picture quantitative: with the original weights the failing target episodes accumulate −2 to −5 of joint-1 lift command before the fingers touch (65: −5.1, 11: −3.9, 56: −3.4, 79: −2.3, 72: −2.1), and all of these become ≥ −0.7 at k = 2 and positive (no net lift) at k ≥ 2.5, while robot1's pre-contact lift also shrinks toward zero. To judge the cost of k > 2 in the approach, I compare the edited policy's actions on the target opening steps (1-12) with the original policy's actions on the matched training episodes at the same steps (arm states nearly identical there, eef within 6 mm): the right perception correction should make these agree. I expect k ≈ 2 to minimise this discrepancy and larger k to increase it; that tells me how much margin I can afford.

```python
print('matched-episode action discrepancy at opening steps 1-12: mean |a_k(target obs) - a_orig(train obs)| (all comps; robot0 arm comps)')
for k in [1.0,1.5,2.0,2.5,3.0,4.0]:
    Wk=edit_qvel(k); d_all=[]; d_r0=[]; d_lift=[]
    for j,s in enumerate(seeds_tg):
        at=act(Wk,tg['obs'][j][1:13]); a_ref=act(W,tr['obs'][s][1:13])
        d_all.append(np.abs(at-a_ref).mean()); d_r0.append(np.abs(at[:,:7]-a_ref[:,:7]).mean())
    # also: discrepancy at closing phase steps (close0 .. contact) between target-with-k and the training reference at matching finger position? skip
    print(f'k={k}: all {np.mean(d_all):.3f}  robot0 arm {np.mean(d_r0):.3f}  max-ep {np.max(d_r0):.3f}')
# natural variation: orig policy, train obs vs train obs of different seeds? Use per-step std of actions across training episodes at steps 1-12
print('natural across-episode std of actions at steps 1-12 (train):', A0tr[:,1:13].std(0).mean().round(3))
# also check: action discrepancy during the target closing phase, comparing the edited target actions with the training action distribution at the same finger position bins
```