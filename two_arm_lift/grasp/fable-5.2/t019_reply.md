HYPOTHESIS: The policy uses robot0's finger velocity as its "still closing, do not lift" signal; in the target environment robot0's gripper slews at half rate, so the signal is half as strong, robot0's arm lifts before the fingers have clamped handle0, giving a missed or misplaced grip that later slips.

Unit-level path patching shows the finger-velocity-to-lift pathway is distributed and additive: doubling the finger-velocity input of all first-layer units moves the lift command on the slow-closing states from +9.1 to -5.8 mm/step, the single-unit effects sum to the same -14.9, and the strongest unit contributes only -1.5 (top 5: -5.5, top 20: -13.4). So the right place to intervene is the two input columns as a whole, not a few units. Before settling, I want to verify that the remaining flipped episodes (seeds 65 and 53, which succeed in training but fail in target with very late or no grasp0) are also started by the early lift rather than by a different mechanism. I will print their timelines next to the training twins around the first grasp attempt.

```python
timeline2(15, 30, 80, 2)   # seed 65
```