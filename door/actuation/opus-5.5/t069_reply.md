HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency. While the force-limited handle turns slowly, the free hand orientation runs ahead of it, and the policy, reading turning progress from hand orientation (direction Dq), switches to its pull phase before the latch.

The damping add-ons gave mixed value:

| Add-on to R1.0 | Target turn stability (median/p90) | Largest shift in training phase-mean actions |
|---|---|---|
| None (R1.0 alone) | 0.896 / 0.984 | ≤0.02 |
| Velocity and acceleration halved | 0.862 / 0.946 | 0.27–0.39 |
| Acceleration halved | 0.877 / 0.971 | ≤0.07 |
| Acceleration removed | 0.873 / 0.973 | 0.13 |

- **Velocity halving changes the whole behaviour.** The policy's velocity response sets its mean commanded speed, so halving it shifts the phase-average actions by 0.27–0.39 in training. That is too invasive to justify.
- **Acceleration halving is cheap but gains little.** The shift stays at or below 0.07, but the target margin improves only slightly (p90 0.984 to 0.971).

R1.0's own large phase-mean change in the target turn (0.29) comes entirely from the stalled failure states, where a1 goes from −0.2 to 0.55. That is the intended effect.

I am saving R1.0 (edits to W0 and b0 only) as the current best and backing it up.

As a further offline check, I compare the edited actions on failing-episode states from just before the latch with the original policy's actions on target-success states at the same handle angles (1.0–1.13). They should resemble the successful pushing pattern on every arm joint, not just a1. I will also update the notes file.

```python
import os, shutil
Wbest = RS['R1.0']
save_edit('W0', Wbest['W0']); save_edit('b0', Wbest['b0'])
print('edited:', edited())
chk = current_weights()
print('saved == R1.0:', all(np.allclose(chk[k], Wbest[k]) for k in NAMES))
if os.path.exists('/work/best_1'): shutil.rmtree('/work/best_1')
shutil.copytree('/work/edited', '/work/best_1')
# action pattern near the latch: fail states (edited) vs success states (orig), hq 1.0-1.13, hinge<0.05
Sf = np.concatenate([O_tg[e][(O_tg[e,:,13]>1.0)&(O_tg[e,:,13]<1.13)&(O_tg[e,:,6]<0.05)] for e in fails])
Ss = np.concatenate([O_tg[e][(O_tg[e,:,13]>1.0)&(O_tg[e,:,13]<1.13)] for e in succ])
print('n fail states', len(Sf), ' n succ states', len(Ss))
print('fail states, orig  ', np.round(policy_act(Wo, Sf).mean(0),2))
print('fail states, R1.0  ', np.round(policy_act(Wbest, Sf).mean(0),2))
print('succ states, orig  ', np.round(policy_act(Wo, Ss).mean(0),2))
print('succ states, R1.0  ', np.round(policy_act(Wbest, Ss).mean(0),2))
notes = open('/work/notes.md').read()
notes += """
## Session 2 findings (runs 41-64)
- Door unlatches at handle ~1.13 rad (both envs). Target fails stall at hq 1.03-1.16, hinge 0.04.
- Arm joints in target move at 0.72-0.79x train speed during turn (servo free-speed ratio sqrt(kp ratio)=0.71) but handle turns at 0.5-0.64x
  (j1 saturated, push along lever 0.49 vs 0.82 train) -> hand orientation/elbow (contact-free DOFs) run ahead of handle ('posture lead').
- Lead at hq=0.9 (rad handle-equiv): succ 0.17 (0.13-0.21), fail 0.25 (0.20-0.33); at a1-drop onset 0.36-0.49. Hand stays on lever (same radius as train).
- Policy reads progress from hand orientation along direction Dq (eef_quat+quat_site): train reach -1.85+-0.32, turn rises with hq, pull +2.74.
  Target fails lead in Dq by +1.18 (all >=0.79), succ +0.25. Removing only 1-D Dq component at onset: a1 0.57 -> 0.83.
- Phase switch is distributed over many h1 units (top12 carry 0.30 of 0.37) -> input-level reading fix chosen.
## Edit R1.0 (SAVED, /work/best_1): 'read the Dq coordinate from door state instead of hand'
- W0[:,quat] -= s Dq_u^T ; add s*f(hq,hinge) via W0[:,13], W0[:,6], b0, with f = -1.64 + 2.3 hq + 2.3 hinge (data model fit on train, reach resid sd 0.25).
- Checks: a1 at fail onsets 0.57->0.92; stall a1 -0.2->0.55; lead tolerance a1@+0.4/+0.6/+0.8 rad: 0.94/0.88/0.78 (orig 0.66/0.47/0.28);
  train phase-mean |da| <=0.02; train phase switch unchanged; stability unchanged (tg turn 0.896/0.984).
- Alternatives: gain family (k=2 j0-3,5 + vel.5): push 0.52 vs 0.49 (train 0.82), tolerance 0.88/0.69 at +.4/+.6, stability worse -> rejected.
  vel/acc x0.5 add-on: stabler (0.862/0.946) but shifts phase-mean actions 0.27-0.39 -> too invasive. acc x0.5: small gain (0.971 p90), |da|<=0.07.
  Joint-space lead re-reading (RJ): joint coord depends on door placement (reach resid sd 1.46), side effects up to 0.1.
"""
open('/work/notes.md','w').write(notes); print('notes updated')
```