HYPOTHESIS: The target gripper's integrated command runs about 3x slower, while the policy times its gripper commands for the fast gripper. Its layer-1 closing→lift mode switch flips about 8–10 steps after the close command on arm cues, while the slower fingers are still in transit, so it lifts and carries with open fingers and tips the carton. Release has the matching lag.

Run 104 supports E1 through the mode switch:
- On recorded target observations, E1 lowers the lift-mode score at steps 9–12 from 0.8–1.0 to 0.3–0.5 in seed 0, and from 0.6–0.8 to 0.1–0.2 in seed 18. Successes stay in closing mode.
- Amplifying the finger-velocity reading of the 8 switch units by ×2 on top of E1 (A2) holds seeds 0, 18, 9 and 22 in closing mode through step 12 (scores -0.1 to -0.4).
- In training, all variants leave the lift mode after contact unchanged (median about 1.0, 10th percentile 0.71–0.75).

There is a catch. The switch score is a proxy, and run 96 showed seed 0's +y drive at steps 8–9 barely changed under E1. So the action-level effect is what decides.

This run compares intended hand motion (world y and z, cm/step) at target steps 7–12 after the close, for orig, E1 and A2. As references I use the same seed's training motion in closing mode (steps 2–5) and lift mode (steps 9–12). A2 earns its place if it pulls the failing seeds' step 7–12 motion from lift-like (+y, +z) toward closing-like, which E1 alone does not do enough. If neither moves the actions, the switch units are not the action bottleneck, and I stop at E1.

```python
def wmot(W,o): return (0.05*policy_act(W,o)[:,:7]@J.T*100)
print("world (y,z) cm/step: target steps 7-12 [orig | E1 | A2]  vs TRAIN same seed [closing steps 2-5 | lift steps 9-12]")
for s in [0,18,9,22,3,1,5,13,4,17]:
    e=tseeds.index(s); tc=first_close(tg,e); o=tg['obs'][e][tc+7:tc+13]
    tct=first_close(tr,s); ot=tr['obs'][s]
    f=lambda m: f"({m[1]:+.1f},{m[2]:+.1f})"
    r=[wmot(W,o).mean(0) for W in [W0o,WC,WA2]]
    rc=wmot(W0o,ot[tct+2:tct+6]).mean(0); rl=wmot(W0o,ot[tct+9:tct+13]).mean(0)
    print(f"seed {s:2d} succ {int(tg['success'][e])}: {f(r[0])} | {f(r[1])} | {f(r[2])}   train: {f(rc)} | {f(rl)}")
```