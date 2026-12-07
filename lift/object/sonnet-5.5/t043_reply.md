HYPOTHESIS: The policy's lateral (y) correction is very weak, about 0.02 mm/step per mm, so in larger-cube episodes the y error is still 14 mm when the hand descends and the open fingertips land on the cube top (mode A). The other two target failures (10 and 15) come from the hold. The cube sits 6–10 mm below the gripper and the eef holds only 0.846–0.850 m, so the cube ends up at 0.837–0.839 m, just under the threshold. That is the sag and slip that E2 targets.

Episode 2 shows mode A in full. For 500 steps g2c y stays at 13–23 mm and the policy never corrects it, so the fingers stay on the cube top. The cause is an under-gained lateral loop, and the cube's larger size only makes it matter. Scaling the policy's reading of g2c y by m is a change to its inputs: it makes the policy see the lateral error as m times larger. That raises the y-correction gain and also delays descent until alignment. I will test it counterfactually with the current E1+E2 weights on all recorded observations. I will measure the commanded eef y-velocity per mm of g2c y, using an eef-displacement-per-action map fitted on free motion, and check that a_grip and the other phases are unchanged. This is supported if the y gain rises about m-fold in the approach and nothing changes elsewhere. It is refuted if a_grip or the hold actions shift noticeably.

```python
W = current_weights()
print({k:v.shape for k,v in W.items()})
mu, sd = NORM['obs_mean'], np.sqrt(NORM['obs_var']+NORM['epsilon']) if 'obs_mean' in NORM else (None,None)
print(type(NORM), list(NORM.keys()) if hasattr(NORM,'keys') else None)
```