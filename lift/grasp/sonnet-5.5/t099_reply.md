HYPOTHESIS: The gz < -3 cm gate is selective only if it is counted on steps where the policy actually commands closing (a7 > 0), because the gripper command is sign-driven; my last count with a7 > -0.5 was too loose and included normal approach steps with a slightly negative a7.

Run 97 showed that 77 of 100 training episodes have steps with gz < -3 cm and a7 > -0.5 before the first lift, but those are approach steps (fs near 79 mm, t = 15-30) where a7 is only mildly negative and the fingers stay open. Only a7 > 0 changes the finger target. After the first lift, the active steps are concentrated in the failures (training eps 8, 22, 37, 38, 57, 65, 84, 86, 89: all failed) plus 3 late successes (15, 23, 54), and in the target in ep 0 and 8, which recovered. I'll recount with a7 > 0 and split the active steps by phase and outcome, to see how many episodes the gate would truly touch before the first lift (premature closing) and after the first lift (absorbing or lost-cube states).

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def gate_stats2(O, A, S, label, thr=-3.0):
    gz = O[:, :, 9] * 100
    fs = (O[:, :, 56] - O[:, :, 57]) * 1000
    act = (gz < thr) & (A[:, :, 7] > 0)
    lifted_once = np.maximum.accumulate(O[:, :, 2] > 0.84, axis=1)
    tt = np.arange(500)[None, :]
    early = act & (tt < 10)
    pre = act & (tt >= 10) & (~lifted_once)
    post = act & (tt >= 10) & lifted_once
    print(f"{label}: steps early {early.sum()}  pre-lift {pre.sum()}  post-lift {post.sum()}")
    for nm, m in (("pre-lift", pre), ("post-lift", post)):
        eps = np.where(m.any(1))[0]
        print(f"   {nm}: {len(eps)} episodes; success among them {S[eps].mean() if len(eps) else float('nan'):.2f}")
        print("     (e, nsteps, first t, fs at first, success):",
              [(int(e), int(m[e].sum()), int(np.where(m[e])[0][0]), int(round(float(fs[e, np.where(m[e])[0][0]]))), int(S[e])) for e in eps])
    return pre, post
pre_tr, post_tr = gate_stats2(TR_O, TR_A, TR_S, "TRAIN")
pre_tg, post_tg = gate_stats2(TG_O, TG_A, TG_S, "TARGET")
# for the pre-lift cases: what does the episode do next? gz 8 steps after first active step
print("pre-lift train eps: gz at first active step and 10 steps later; fs 10 steps later")
for e in np.where(pre_tr.any(1))[0]:
    t = np.where(pre_tr[e])[0][0]
    print(e, round(float(TR_O[e, t, 9]*100), 2), round(float(TR_O[e, min(t+10, 499), 9]*100), 2), round(float((TR_O[e, min(t+10,499), 56]-TR_O[e, min(t+10,499), 57])*1000), 1), int(TR_S[e]))
```