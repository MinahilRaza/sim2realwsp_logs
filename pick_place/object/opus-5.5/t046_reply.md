HYPOTHESIS: The carton is about 3.7 cm shorter. The policy's descent depth and close timing come mainly from proprioception (an absolute hand height of about 0.93 m), not from the carton's height, so it closes at the shorter carton's top edge and misses.

The counterfactual confirms this. Shifting the perceived carton height by ±1.85 cm, or the eef_pos z input by ±3 cm, changes the commanded descent speed by less than 0.1 mm/step (about 1.0 mm/step baseline) and the gripper command by only about 0.05. So the network barely reads the carton height or the eef_pos z field while approaching. Target successes still grasp lower (eef_z about 0.89), so some recovery happens after a missed close. I will trace two target successes (seeds 2 and 8) step by step around the grasp to see whether a re-grasp loop (close, miss, reopen, descend) produces the lower grasp. A miss-reopen-descend pattern would confirm that the fix should prevent the premature close and keep the hand descending to the shorter carton's grasp height.

```python
for s in [8,2]:
    i=list(seeds_tg).index(s)
    print('seed',s)
    for t in range(44,84,2):
        a=To[i,t]; b=Om[i,t]
        print(f" t{t} TG ez {a[51]:.3f} rz {a[51]-a[9]:+.3f} g {Ta[i,t,7]:+.2f} fq {a[60]:.3f} tl {tilt(a[10:14][None])[0]:3.0f} ph {tg['phases'][i,t].astype(int)} | TR ez {b[51]:.3f} rz {b[51]-b[9]:+.3f} g {Am[i,t,7]:+.2f} fq {b[60]:.3f} ph {tr['phases'][s,t].astype(int)}")
```