HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed, and the policy, which reads its low joint_vel as "arriving", closes the gripper too early and above or off the carton, toppling it or pinching weakly.

In carry, best_1 keeps the gripper closed at every recorded target release step (12/12). The delay is only 1–4 steps, after which it opens. So it shifts release slightly later, toward the throw distance training assumed, and changes nothing else. It cannot rescue ep 13, whose x lag is ~7 cm, but it does not harm placement. In train recordings it delays 68% of releases by a step or so, which is harmless given training's 10 cm landing margin. The biggest remaining loss is still the ~50% "high" first closures the probe predicts for best_1 on the target. Next I'll look inside the probe traces of high cases to separate two possibilities:
- the policy deliberately starts a sustained close at relz ≈ 9 cm because the descent is slow;
- delayed closing pulses accumulate.
Each points to a different fix.

```python
print(inspect.getsource(closure_trace)[:1500])
```