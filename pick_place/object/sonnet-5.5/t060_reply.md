HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. The saved gate, referenced to the carton top, fixes this by holding the gripper open until the hand is 2 cm below the top while the carton is in the start bin.

No existing layer-0 unit cleanly encodes "carton in start bin": the best separation is 1.85, and in the start bin those units span the full range from −1 to +1. So the second gate condition still needs its own repurposed unit, and I keep units 88 and 222. Their importance is close to that of the quietest units, so switching would gain little.

The remaining gap is predictive. The recorded target approaches stop at the early gable pinch, so they never show what happens when the hand keeps sinking with open fingers. To estimate this, I will reuse the earlier hand_shift_obs tool, which moves the hand downward consistently (joints by IK, eef). Starting from each target episode's early-close state, I will lower the hand in 5 mm steps with the fingers fully open and query both the original and the gated policy. For the gate to work as intended, the gated policy must keep intending to descend above s0 and must switch to closing once s < −2 cm.

```python
print(inspect.getsource(hand_shift_obs))
```