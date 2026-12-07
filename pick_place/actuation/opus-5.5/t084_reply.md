HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed, and the policy, which reads its low joint_vel as "arriving", closes the gripper too early and above or off the carton, toppling it or pinching weakly.

The kernel still holds XS, the stored first-closure probe results for candidate set C7 (orig, vel1.2+QP, vel1.4, vel1.4+QP, vel1.6+QP, b7 −0.3) across five plants (target d2, d1, d3, mid-stiff, train). Printing it will give me the full trade-off table without spending compute on re-running. I want to know whether vel1.4 alone keeps the train plant closing while getting most of the target gain. If it does, that would argue for a more robust, simpler edit than best_1.

```python
rows = []
for (cn, pn), v in XS.items():
    c_ = v[0] if isinstance(v, tuple) else v
    rows.append((cn, pn, c_ if isinstance(c_, dict) else str(c_)[:80], (v[1] if isinstance(v, tuple) and len(v) > 1 and np.isscalar(v[1]) else None)))
import pandas as pd
df = pd.DataFrame([(r[0], r[1], r[2].get('good'), r[2].get('high'), r[2].get('offset'), r[2].get('none'), r[3]) for r in rows],
                  columns=['cand','plant','good','high','offset','none','med_step'])
print(df.pivot(index='cand', columns='plant', values='good'))
print(df.pivot(index='cand', columns='plant', values='none'))
print(df.pivot(index='cand', columns='plant', values='high'))
print(df.pivot(index='cand', columns='plant', values='offset'))
```