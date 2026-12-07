HYPOTHESIS: The target gripper moves about 3x slower, and the policy's switch from "descend and close" to "lift and carry" does not wait for the fingers: it is triggered by hand/carton geometry, not by finger opening or finger velocity, so in the target environment the arm leaves before the grip is made.

The counterfactual passes show that at the moment of the switch (steps 78–80 in seed 0) the lifting commands stay strongly negative (joint 1 about −2 to −3, joint 3 about −1.5 to −2.7 before clipping) for every finger opening from 80 to 30 mm and every finger velocity I substituted; only the gripper command itself has a mild dependence on finger state. So the arm does not read the fingers to decide when to lift, and the same recorded decision happens in both environments at the same step. That rules out a pure "recalibrate the finger-velocity input" fix for the grasp. Before choosing a fix I need to understand the other failure type (seeds 4 and 17: grasped, lifted, carried, never placed) and how target successes differ from failures at the release. I will print the late-phase timeline (carton position, hand position, opening, gripper command, phases) for seeds 4 and 17 and a matched success, to see whether slow opening causes the carton to be dragged out or never released.

```python
pn = list(tg['phase_names'])
def timeline(O, A, P, R, e, ts, tag):
    print(f'--- {tag}: t | a7 | width mm | eef xyz | milk xyz | dist eef-milk cm | phases(reach,grasp,lift,carry,place,back) | r')
    for t in ts:
        d = np.linalg.norm(O[e, t, ee] - O[e, t, mp]) * 100
        print(f'{t:4d} | {A[e, t, 7]:+.2f} | {finger_width(O[e, t])*1000:5.1f} | {O[e, t, ee]} | {O[e, t, mp]} | {d:5.1f} | {P[e, t].astype(int)} | {R[e, t]:.2f}')

for s in [4, 17]:
    j = int(np.where(seeds_t == s)[0][0]); i = idx_tr[j]
    c = tg['phase_first_step'][j, 3]
    ts = list(range(c - 6, c + 60, 4)) + [c + 80, c + 120, 499]
    timeline(O_tg, A_tg, tg['phases'], tg['rewards'], j, ts, f'TARGET seed {s} (fail), carry first at {c}')
    c2 = tr['phase_first_step'][i, 3]
    ts = list(range(c2 - 6, c2 + 40, 4)) + [499]
    timeline(O_tr, A_tr, tr['phases'], tr['rewards'], i, ts, f'TRAIN seed {s} (success), carry first at {c2}')
```