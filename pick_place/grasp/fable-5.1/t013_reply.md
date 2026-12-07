HYPOTHESIS: the target gripper actuates ~3x more slowly while the policy's arm timing is set by arm/carton configuration (it never waits for the fingers), so the arm carries off before the fingers close (8/10 failures: carton dragged/toppled) or drifts past the drop point before the fingers open (2/10: carton released outside the compartment).

A linear rescale of the arm output rows would slow joints non-uniformly (speed ratios 0.4–0.8 at s=0.33 because of saturation) and would push the velocity inputs the policy relies on out of distribution, so before committing to it I want to understand why 10 target episodes still succeed with the slow gripper: if in those episodes the arm naturally paused longer at the grasp pose (e.g. the hand arrived from a direction that required a longer descent), that tells me how much extra dwell time is needed and whether a modest slowdown of only the post-close arm motion would suffice. I print the grasp window of two target successes.

```python
show(15, 48, 100, 3)   # seed 15 target success (grasp 69)
show(1, 90, 150, 3)    # seed 1 target success (grasp 117)
```