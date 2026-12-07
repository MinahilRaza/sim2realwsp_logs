HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's descent is feed-forward (ignores height inputs) so the fingertips land on top of the handle loop/wall while still 4–9 cm inboard of the bar, friction stalls the arm, and the gripper never reaches the bar.

The last run showed that premature gripper closure is rare in the target (2 arm0 episodes, 4 arm1 episodes, all late or transient), so it is not a main failure mode — the stall-on-loop-top remains the cause. Candidate 2 ('float') is saved as the current edit. With 70 runs left I will (1) re-verify that /work/edited equals /work/best_2 and that my kernel helpers (FK/zdot, gate functions) still exist, and (2) then run an additional offline check I have not done: find training states that resemble the target stall (hand resting at loop-top height, stationary, not grasped) and see how the policy naturally recovers there, which would confirm or refute that a small lift plus the policy's own outward push leads to a grasp. If the recovery pattern in training matches "lift slightly → slide out → drop onto bar", the float is supported; if training recoveries instead retract inboard, I need to rethink.

```python
import numpy as np, os, glob
g = sorted(k for k in globals().keys() if not k.startswith('_'))
print(len(g)); print(g[:200])
# verify current edit equals best_2
same = {}
for n in ['W0','b0','W1','b1','W2','b2']:
    a = np.load(f'/work/edited/{n}.npy'); b = np.load(f'/work/best_2/{n}.npy')
    same[n] = (a.shape==b.shape and np.array_equal(a,b))
print('edited==best_2:', same)
for n in ['W0','b0','W1','b1','W2','b2']:
    a = np.load(f'/work/edited/{n}.npy'); o = load_original(n)
    d = np.abs(a-o); print(n, 'n changed', int((d>0).sum()), 'max', float(d.max()))
```