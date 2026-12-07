HYPOTHESIS: Gating on "cube more than 3 cm below the eef" alone (any finger opening) is the better design, because in the frozen state the policy wants to close even when the fingers read as open (a7 stays +0.97), so a gate that releases as the fingers open would just re-close them.

Run 96 showed that when the fingers read as open in the frozen state, the arm wakes up (|a_arm| 0.03 at 1 mm, 0.5 at 40 mm, 0.87 at 80 mm, with approach-direction projection +1.16), so the policy does want to approach. But a7 stays at +0.97, so the original policy would immediately close again. A gate that depends on fs would release as soon as the fingers open and the arm has only moved a little. A gate that depends on gz alone keeps the command at -1 until the eef is within 3 cm of the cube, so the fingers can open completely and the arm can descend with them open. Now I'll quantify what this gate would touch in the recorded data: for all 120 episodes, count the steps with gz < -3 cm and a7 > -0.5 (steps where the gate would change the command), split by whether it is in the first 10 steps, before first lift, or after the first lift, and by episode outcome.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
F = OBS_FIELDS
def gate_stats(O, A, S, label, thr=-3.0):
    gz = O[:, :, 9] * 100
    fs = (O[:, :, 56] - O[:, :, 57]) * 1000
    act = (gz < thr) & (A[:, :, 7] > -0.5)
    lifted_once = np.maximum.accumulate(O[:, :, 2] > 0.84, axis=1)
    tt = np.arange(500)[None, :]
    early = act & (tt < 10)
    pre = act & (tt >= 10) & (~lifted_once)
    post = act & (tt >= 10) & lifted_once
    print(f"{label}: eps with any gate-active step (t>=10): {((pre|post).any(1)).sum()} / {O.shape[0]}")
    print(f"   steps early {early.sum()}  pre-lift {pre.sum()}  post-lift {post.sum()}")
    for nm, m in (("pre-lift", pre), ("post-lift", post)):
        eps = np.where(m.any(1))[0]
        print(f"   {nm}: episodes {len(eps)}; success among them {S[eps].mean() if len(eps) else float('nan'):.2f}; list (e, nsteps, first t, fs at first, success):")
        print("     ", [(int(e), int(m[e].sum()), int(np.where(m[e])[0][0]), round(float(fs[e, np.where(m[e])[0][0]]), 0), int(S[e])) for e in eps][:40])
gate_stats(TR_O, TR_A, TR_S, "TRAIN")
gate_stats(TG_O, TG_A, TG_S, "TARGET")
# a7 original at early steps (t<10)
print("mean original a7 at t=0..9 over train:", TR_A[:, :10, 7].mean(0))
print("gz at t=0..9 (cm) mean:", (TR_O[:, :10, 9] * 100).mean(0))
```