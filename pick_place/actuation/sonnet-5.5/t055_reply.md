HYPOTHESIS: The target environment has a 2-step action delay (arm and gripper) and a softer arm controller (kp about 19-20 instead of 50), which make the arm slower and the policy's velocity-based gripper gate too weak, so it closes early; the delayed loop also drives a slow limit cycle.

Run 51 rebuilt the edit from the original weights with deterministic formulas. It equals the earlier edit to 2e-16, and the saved copy is in /work/best_2. As a last robustness check on the input-scaling factor, I'll sweep c over 1.0, 1.2, 1.4, 1.6 and 2.0 around the same raw-zero anchor, with the arm gain g left out because it does not touch a7. For each c I compute the open-loop metrics on the recorded observations: premature-close fraction by carton distance, a7>0 while grasped, early far-away sustained close, and training a7 sign flips. If c = 1.4 is not a tuned point, the premature-close fraction at 0.17-0.25 m should fall smoothly and be roughly the training reference at c about 1.4. The a7 behaviour while holding the carton should stay stable across c.

```python
import numpy as np
Wb = {n: load_original(n).astype(np.float64) for n in NAMES}

def make_W(cc):
    W = {n: v.copy() for n, v in Wb.items()}
    W['W0'][:, J] *= cc
    W['b0'] = Wb['b0'] - (cc - 1.0) * (Wb['W0'][:, J] @ x_rest[J])
    return W

def a7_of(W, obs):
    sh = obs.shape[:-1]
    return np.asarray(policy_act(W, obs.reshape(-1, 64))).reshape(*sh, 8)[..., 7]

def stats(D, a7):
    obs = D['obs']; ph = D['phases']
    d = np.linalg.norm(obs[..., 0:3], axis=-1)
    ng = ~ph[..., 1] & ~ph[..., 4]
    out = []
    for lo, hi in [(0.10, 0.13), (0.13, 0.17), (0.17, 0.25)]:
        m_ = ng & (d >= lo) & (d < hi)
        out.append((a7[m_] > 0).mean())
    g_ = (a7[ph[..., 1]] > 0).mean(); l_ = (a7[ph[..., 2]] > 0).mean()
    # early sustained close (3 consecutive a7>0 from step>=3, within first 40 steps) and far from carton
    early = 0
    for e in range(obs.shape[0]):
        pos = a7[e] > 0
        for t in range(3, 40):
            if pos[t:t+3].all():
                early += 1; break
    return out, g_, l_, early / obs.shape[0]

print("c    | target premature-close frac (.10-.13/.13-.17/.17-.25) | grasp a7>0 | lift a7>0 | early-close eps | train premature-close frac | train grasp a7>0")
for cc in [1.0, 1.2, 1.4, 1.6, 2.0]:
    W = make_W(cc)
    at = a7_of(W, tg['obs']); ar = a7_of(W, tr['obs'])
    st, gt, lt, et = stats(tg, at)
    sr, gr, lr, er = stats(tr, ar)
    print(f"{cc:.1f} | {st[0]:.2f}/{st[1]:.2f}/{st[2]:.2f} | {gt:.3f} | {lt:.3f} | {et:.2f} | {sr[0]:.2f}/{sr[1]:.2f}/{sr[2]:.2f} | {gr:.3f}")
```