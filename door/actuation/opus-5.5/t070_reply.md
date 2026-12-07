HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency. While the force-limited handle turns slowly, the free hand orientation runs ahead of it, and the policy, reading turning progress from hand orientation (direction Dq), switches to its pull phase before the latch.

R1.0 is saved (W0 and b0) and backed up to /work/best_1.

The last comparison was dominated by deep stall states: 1782 of the failing-episode states at handle 1.0–1.13 come from the hundreds of stalled steps, where the lead exceeds 1 rad. There R1.0 restores a1 only to 0.68 and drives a4 to −0.97, against the successful pattern of a1 about 0.97 and a4 about −0.26. An edited policy that keeps pushing should never reach those states, so they are the wrong yardstick.

The relevant comparison is the window around the original onset (t_on − 15 to t_on + 10), where the edited policy must choose to keep pushing. I compare the actions of R1.0 and of the joint-half variant there against the original policy on target successes at matched handle angles. I also break the window down by step relative to onset, to see how quickly a1 and a4 drift as the lead grows. If R1.0 matches the success pattern (a1 ≥ 0.9, a4 near −0.3) through about onset + 10, it is sufficient. If a4 or a1 drift away early, the joint-reading component is needed.

```python
win = np.concatenate([O_tg[e, ons[e]-15:ons[e]+11] for e in fails])
hq_lo, hq_hi = win[:,13].min(), win[:,13].max()
Ss2 = np.concatenate([O_tg[e][(O_tg[e,:,13]>=hq_lo)&(O_tg[e,:,13]<=hq_hi)] for e in succ])
print(f'window hq range {hq_lo:.2f}-{hq_hi:.2f}; n fail-window {len(win)}, n succ {len(Ss2)}')
print('succ states, orig       ', np.round(policy_act(Wo, Ss2).mean(0),2))
for name, Wd in [('orig',Wo),('R1.0',RS['R1.0']),('RQ1+RJ.5',RS['RQ1+RJ.5'])]:
    print(f'fail window, {name:9s}', np.round(policy_act(Wd, win).mean(0),2))
print('per offset from onset (a1, a4) for orig | R1.0 | RQ1+RJ.5:')
for off in [-15,-10,-5,0,5,10]:
    S = np.stack([O_tg[e, ons[e]+off] for e in fails])
    r = [policy_act(Wd, S).mean(0)[[1,4]] for Wd in (Wo, RS['R1.0'], RS['RQ1+RJ.5'])]
    print(f'{off:+3d}: hq {S[:,13].mean():.2f} ', ' | '.join(f'{x[0]:+.2f},{x[1]:+.2f}' for x in r))
```