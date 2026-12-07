HYPOTHESIS: The target changes the gripper–handle contact so the lever isn't held as securely (most likely lower friction, possibly a thinner lever). The fingers that in training stay blocked open around the lever (~3.3 cm each) close to ~1.9 cm, the eef drifts out along and away from the lever while turning, and the handle stalls before the latch releases.

Commanded gripper actions are the same in both environments (a7 ≈ 0 during approach and turning), so the policy isn't choosing a weaker squeeze. The fingers simply close further in the target (0.018–0.022 vs 0.030–0.039). The axial offset from the lever is 2–3.8 cm in target failures versus 0.6–1.8 cm in training. Ep 1, the success with fingers still blocked open at 0.034, had the smallest drift. To tell "lower friction" (fingers stay at lever thickness until the lever slides out progressively) from "thinner lever" (fingers immediately settle at a new smaller stable width), I'll print paired time series from first contact to step 160. These cover finger opening, distance, and the lever-frame coordinates for a training/target pair. Gradual drift with fingers closing as the eef slides points to friction; an immediate new stable width points to geometry.

```python
for e in [2,7]:
    Ltr=eef_in_lever(O_tr,e)[0]; Ltg=eef_in_lever(O_tg,e)[0]
    print('episode',e,'t* ',first[e])
    print(' t   | tr: hq   fing   d    rad  tang  ax   a7  | tg: hq   fing   d    rad  tang  ax   a7')
    for t in range(first[e]-4, 165, 6):
        print('%4d | %5.2f %.4f %.3f %5.1f %5.1f %5.1f %5.2f | %5.2f %.4f %.3f %5.1f %5.1f %5.1f %5.2f'%(t,O_tr[e,t,13],O_tr[e,t,60],np.linalg.norm(O_tr[e,t,10:13]),*(Ltr[t]*100),A_tr[e,t,7],
              O_tg[e,t,13],O_tg[e,t,60],np.linalg.norm(O_tg[e,t,10:13]),*(Ltg[t]*100),A_tg[e,t,7]))
```