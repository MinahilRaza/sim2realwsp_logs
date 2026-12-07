HYPOTHESIS: The target environment has a 2-step action delay (arm and gripper) and a softer arm controller (kp about 19-20 instead of 50), which together make the arm slower and the policy's velocity-based gripper gate too weak, so it closes early; the delayed loop also drives a slow limit cycle.

The last run showed that, with the loop radius computed with output clipping, velocity/acceleration input scaling c=1.4 combined with an arm-output gain g=0.5 brings the fraction of target states with radius above 1 from 0.29 (original) to 0.02. That is the setting candidate A already uses. Before finalising, I will check exactly what is saved. I will compare the edited and original policies on target and training observations (a7 sign agreement with matched training states, arm action magnitude, and the premature-close fraction), and write the result to the notes. A confirmed fix shows a7 behaviour on target states close to the training reference, with the arm drive reduced but not collapsed. A refuted fix would show large a7 changes in the slow or late phases, or an arm drive too small to finish within 500 steps.

```python
import numpy as np, json
W_o = {n: load_original(n) for n in NAMES}
W_e = {n: load(n) for n in NAMES}
print("edited:", edited())
for n in NAMES:
    print(n, "max abs diff", float(np.abs(W_e[n]-W_o[n]).max()))

# column ratios of W0 by obs group
print("--- W0 column scale by obs field")
for name, sl in OBS_FIELDS.items():
    idx = np.arange(64)[sl]
    rat = []
    for j in idx:
        o = W_o['W0'][:, j]; e = W_e['W0'][:, j]
        if np.linalg.norm(o) > 0:
            rat.append(float(e @ o / (o @ o)))
    print(f"{name:20s} {np.round(rat,3)[:7]}")
print("--- W2 row scale")
for i in range(8):
    o = W_o['W2'][i]; e = W_e['W2'][i]
    print(i, round(float(e@o/(o@o)),3), "b2:", round(float(W_o['b2'][i]),3), "->", round(float(W_e['b2'][i]),3))
print("b0 changed units:", int((np.abs(W_e['b0']-W_o['b0'])>1e-9).sum()))
print("W1,b1 untouched:", np.array_equal(W_e['W1'], W_o['W1']), np.array_equal(W_e['b1'], W_o['b1']))
```