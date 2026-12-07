HYPOTHESIS: The target environment has a 2-step action delay (arm and gripper) and a softer arm controller (kp about 19-20 instead of 50), which make the arm slower and the policy's velocity-based gripper gate too weak, so it closes early; the delayed loop also drives a slow limit cycle.

Run 43 shows that release is not the problem. In both environments there are no states with the carton in the compartment while the hand is still within 4.2 cm. Placement and back-off always start together, and a7 chatters around zero after placement (about 0.4-0.5 positive) with or without the edit. All 9 target failures come before placement. In 7 of them the same start state succeeded in training; the failures are no grasp (eps 2, 16, 18) or a grasp followed by no lift or carry (eps 1, 9, 10, 13) and the like. Episodes 5 and 19 also fail in training. I'll look at the post-grasp failures (eps 1, 5, 9, 10, 13): whether fingers lose contact, whether a7 dips below zero during lift, and whether the edit removes those dips.

```python
import numpy as np
fo_names = ['reach','grasp','lift','carry','place','back_off']
ao_t, ae_t = res['target']
obs = tg['obs']; ph = tg['phases']
fw = obs[..., 60] - obs[..., 61]   # finger opening proxy (qpos0 - qpos1)
for e in [9, 13, 1, 10, 5]:
    g = ph[e, :, 1]
    on = np.where(g)[0]
    s = on[0] if len(on) else 0
    # grasp on/off segments
    d = np.diff(g.astype(int))
    ons = np.where(d == 1)[0] + 1; offs = np.where(d == -1)[0] + 1
    print(f"--- ep{e}: grasp onsets {ons[:8].tolist()}  offsets {offs[:8].tolist()}  (n onsets {len(ons)})")
    rng = range(max(s - 3, 0), min(s + 26, 500), 1)
    print("  t  grasp lift |  a7_orig a7_edit | width    |v|arm  m2e  z-z0")
    z0 = obs[e, 0, 9]
    for t in rng:
        v = np.linalg.norm(obs[e, t, 35:42])
        print(f" {t:3d}  {int(g[t])}     {int(ph[e, t, 2])}   | {ao_t[e, t, 7]:+.2f}  {ae_t[e, t, 7]:+.2f} | {fw[e, t]:.4f}  {v:.2f}  {np.linalg.norm(obs[e, t, 0:3]):.3f}  {obs[e, t, 9]-z0:+.3f}")
```