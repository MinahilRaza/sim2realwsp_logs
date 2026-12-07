HYPOTHESIS: The target cube is larger (half side ~2.4–2.5 cm vs 2.0–2.2 cm) and heavier, so (1) the policy's untrained response to the wider/asymmetric finger readings plus impedance sag lets the held cube drift below the 4 cm threshold, and (2) the policy's lateral descent offset along the finger axis makes fingers land on top of the bigger cube in some approaches.

The previous session saved a combined edit A+B+D(-1 cm) (finger antisymmetrisation, opening remap, perceive-lower by 1 cm) that addresses the hover-sag mode, and run 40 tested a candidate for the collision-recovery behaviour with only a small effect (a7<0 fraction 0.47→0.54 on empty-closed states), so that candidate was not adopted. I now need to re-establish the kernel state (which helper variables still exist), verify that /work/edited matches /work/best_1, and then decide whether a robust fix for the top-collision mode (lateral approach offset) is worth adding. First I will inspect the kernel namespace and the saved edit so that subsequent checks reuse the same helpers and the same baseline numbers.

```python
import numpy as np, os
print([k for k in dir() if not k.startswith('_')][:200])
for n in ['W0','b0']:
    e = np.load(f'/work/edited/{n}.npy'); b = np.load(f'/work/best_1/{n}.npy')
    print(n, e.shape, np.abs(e-b).max(), np.abs(e-load_original(n)).max())
print(edited())
```