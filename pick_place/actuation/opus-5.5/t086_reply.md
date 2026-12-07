HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed, and the policy, which reads its low joint_vel as "arriving", closes the gripper too early and above or off the carton, toppling it or pinching weakly.

XS holds per-episode results of a different probe (crossing of the carton-top plane, classes clean/narrow/offset/stall), not the first-closure probe. I'll tabulate class counts per candidate and plant. That recovers the stored comparison of vel1.2+QP, vel1.4, vel1.4+QP, vel1.6+QP and b7 −0.3 across target-like and train plants, in particular how many train-plant runs stall.

```python
from collections import Counter
tab = {}
for (cn, pn), v in XS.items():
    tab[(cn, pn)] = Counter(r[0] for r in v)
cls_all = sorted(set(c for t in tab.values() for c in t))
for c_ in cls_all:
    d_ = {k: t.get(c_, 0) for k, t in tab.items()}
    s_ = pd.Series(d_).unstack()
    print('class', c_); print(s_)
```