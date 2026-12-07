HYPOTHESIS: The target pot is about 20% larger and heavier, with a higher rim and handles further out. The policy's approach lands the open fingers on the rim inside the bar and presses down; the heavy pot does not slide, so the gripper parks. The policy's hold set point, tuned to the smaller pot, also leaves the pot only marginally above 10 cm.

The comparison separates the two components in the surrogate, target starts:

| Variant | P(no wedge, both arms) | Clean-grasp-zone reach r0/r1 |
|---|---|---|
| Original | 0.612 | 0.68/0.62 |
| E1 only | 0.618 | 0.78/0.81 |
| Gate only | 0.683 | 0.60/0.63 |
| E1 + gate (WG2) | 0.728 | 0.75/0.70 |

So both parts contribute. E1 also raises the target hold up-command by about +3/+7.5 mm/step, while the gate alone leaves it unchanged. The variant with a hold-pose shift for robot1 (E1b) overshoots during the approach (-43 mm), and its total hold gain is no better than WG2's, so I keep E1. One worry remains: with the gate, robot0 reaches the grasp pose less often in free space (0.59 versus 0.70 with E1 alone). On the real recorded data I'll check how often the gate fires in the 15 steps before a successful first grasp, in both environments, and how much it changes the commanded motion there. Firing in many such states would mean it can block grasps that currently succeed, and I'd shrink the radius or narrow the band.

```python
def pregrasp_check(Oarr, D, W_, r, win=15):
    on_, dv_, n_ = [], [], 0
    for e in range(len(Oarr)):
        if not D['success'][e]: continue
        g1st = D['phase_first_step'][e, 2+r]
        if g1st < 0: continue
        ts_ = np.arange(max(0, g1st-win), g1st+1)
        O_ = Oarr[e, ts_]
        Gi = gate_band_spec[0](O_, r); on_.append(Gi > 0.5)
        a0_ = np.clip(np.asarray(policy_act(Wo, O_)), -1, 1)[:, 8*r:8*r+7]; a1_ = np.clip(np.asarray(policy_act(W_, O_)), -1, 1)[:, 8*r:8*r+7]
        dv_.append(cart_from_a(O_, a1_, r)*1000 - cart_from_a(O_, a0_, r)*1000); n_ += 1
    on_ = np.concatenate(on_); dv_ = np.concatenate(dv_)
    return n_, on_.mean(), np.median(dv_, 0), np.mean(np.linalg.norm(dv_, axis=1) > 10)
for nm_, Oarr, D in [('TRAIN', Otr, tr), ('TARGET', Otg, tg)]:
    for r in (0,1):
        n_, onf, mdv, big = pregrasp_check(Oarr, D, WG2, r)
        print(f"{nm_} r{r}: succ eps {n_}, pre-grasp(15) gate-on frac {onf:.3f}, median d(cmd) out/side/up mm {np.round(mdv,1)}, frac |d cmd|>10mm {big:.3f}")
# per-episode: which target successes have gate on before their first grasp?
for e in range(20):
    if not tg['success'][e]: continue
    s_ = []
    for r in (0,1):
        g1st = tg['phase_first_step'][e, 2+r]
        if g1st < 0: s_.append(f"r{r}: no grasp"); continue
        Gi = gate_band_spec[0](Otg[e, :g1st+1], r)
        s_.append(f"r{r}: grasp@{g1st} gate-on steps before {int((Gi>0.5).sum())}")
    print('seed', int(tg['seed'][e]), ' | '.join(s_))
```