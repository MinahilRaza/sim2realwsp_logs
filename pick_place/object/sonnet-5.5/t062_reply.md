HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. The saved gate, referenced to the carton top, fixes this by holding the gripper open until the hand is 2 cm below the top while the carton is in the start bin.

The continued-descent probe supports the gate.
- In 18 of the 20 target episodes, the gated policy with open fingers keeps intending to descend above the threshold (median −9 to −24 mm intended dz). It then closes on its own at s between −2.2 and −2.6 cm, the predicted body-level band. This includes the environment-caused failures (seeds 1, 4, 25, 35, 37) and seed 40.
- In training, all 99 probes close below −2 cm (median −2.5 cm), and 98% descend above the threshold.

Two target cases need a closer look. In seed 5 the close started 4.7 cm above the top, so my 6.5 cm probe range ended before reaching −2 cm. In seed 15 the intended descent near the threshold is about zero, which could mean a stall. I will print full depth profiles for both, extending seed 5's range to 9 cm. If seed 5 closes once past −2 cm and seed 15's intended motion is only briefly flat (or the release is immediate), neither indicates a structural deadlock.

```python
for e in (5,13):
    r_ = dfc[(dfc.env=='tg')&(dfc.e==e)].iloc[0]
    ob_state = tg['obs'][e, int(r_.t_on)]
    s_, gG, dzG = descent_probe(ob_state, WG, shifts=np.arange(0,-0.0901,-0.005))
    _, gO_, dzO = descent_probe(ob_state, Worig, shifts=np.arange(0,-0.0901,-0.005))
    print(f'target ep {e} seed {tg["seed"][e]} t_on {int(r_.t_on)}')
    print('  s      gO     gG    dzO(mm) dzG(mm)')
    for k in range(len(s_)): print(f' {s_[k]:+.3f} {gO_[k]:+.2f} {gG[k]:+.2f} {dzO[k]:+6.1f} {dzG[k]:+6.1f}')
```