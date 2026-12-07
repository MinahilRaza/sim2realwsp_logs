HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed, and the policy, which reads its low joint_vel as "arriving", closes the gripper too early and above or off the carton, toppling it or pinching weakly.

The crossing-plane probe (XS) is a coarser, older probe. It confirms the earlier picture: vel scaling makes clean or offset crossings replace most narrow (pre-closed) crossings on target-like plants. In the train plant, vel1.4 causes 11–13 stalls and vel1.6 causes 28. My notes say the calibrated first-closure probe is the trusted one, but they hold no results for candidate set C8 (best_1 plus gripper_qvel gain or opening offset), which I built after saving best_1. I'll time one closure_summary call and look at the plants_y configurations, then evaluate C8 on all plants within the time limit. This checks whether any refinement beats best_1 before I finalise.

```python
import time
print({k: (type(v).__name__, (v[1], v[2]) if isinstance(v, tuple) and len(v) >= 3 else None) for k, v in plants_y.items()})
t0_ = time.time()
pv = plants_y['tg d2']
cnt_b1, med_b1, _ = closure_summary(C8['best_1'], *pv) if isinstance(pv, tuple) else (None, None, None)
print('best_1 tg d2', cnt_b1, med_b1, 'time', round(time.time() - t0_, 1))
```