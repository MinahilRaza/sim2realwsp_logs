HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls (pressing harder than it would in training, because its shoulder command also depends on absolute height); at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 70, with the crude contact model, supports the saved edit and sharpens two points. The share of target starts where both arms get into their handles rises from 0.29 (original) and 0.33 (B alone) to 0.72 with the saved edit, while training stays at 0.68 against 0.71; the delay does most of this work (A without B: 0.68). Strength x0.85 is as good as x1.0 in the target (0.73) and better in training (0.74), while x1.15 is worse (0.60), so the good region lies at or slightly below x1.0. Second, the per-yaw table shows that robot1 needs the delay only at negative yaw, where the original gets 0.50 to 0.67 and the edit 1.00. At positive yaw up to +40 the original is already at about 0.9, and in the steepest bin the edit lowers robot1 from 0.44 to 0.12. Robot1's own early drive is weak at negative yaw (about 1.5 to 1.7) and strong at positive yaw (about 3.0), so a gamma matched to the weak side would delay it only where the delay helps and leave the strong-drive cases nearly untouched. The natural principled value is the target-calibrated one: median early pre-clip in the target divided by the median early projection there, giving 2.90 for robot0 and 1.72 for robot1. This run compares the saved gammas, the target-calibrated ones, and two lower values for robot1 (1.5 and 1.3) with both yardsticks and per yaw bin. If the target-calibrated values sit inside a flat region, I will adopt them.

```python
g_tcal = {0: float(np.median(PCB_tgB[:, 3:13, 1]) / np.median(PB_tg[:, 3:13])), 1: float(np.median(PCB_tgB[:, 3:13, 9]) / np.median(PB_tg[:, 3:13]))}
print('target-calibrated gammas:', {k: round(v, 3) for k, v in g_tcal.items()}, '| saved gammas:', {k: round(float(v), 3) for k, v in gamB.items()})
VAR = {'saved (3.03,1.97)': dict(gamB), 'target-cal': g_tcal, '(3.03,1.5)': {0: gamB[0], 1: 1.5}, '(2.90,1.3)': {0: g_tcal[0], 1: 1.3}, '(2.90,1.0)': {0: g_tcal[0], 1: 1.0}}
OUT = {}
for nm, g_ in VAR.items():
    Wv = edit_shoulder_dir(W_B, d_B, mref_B, g_)
    fz = eval_cand(nm + ' [freeze]', Wv, show=False); ct = contact_eval(nm, Wv, show=False); OUT[nm] = (fz, ct)
    line = f'{nm:18s}'
    for env in ('TARGET', 'TRAIN'):
        c0, c1 = fz[env]['clean']; e0 = ct[env]['t_enter'][0] >= 0; e1 = ct[env]['t_enter'][1] >= 0
        line += f' | {env}: clean {c0.mean():.2f}/{c1.mean():.2f} both {(c0 & c1).mean():.2f}; entered {e0.mean():.2f}/{e1.mean():.2f} both {(e0 & e1).mean():.2f}; t_enter med {np.median(ct[env]["t_enter"][0][e0]):.0f}/{np.median(ct[env]["t_enter"][1][e1]):.0f}'
    print(line)
    print(f'      TARGET entered by yaw: {cr_yaw(ct)}')
    print(f'      TRAIN  entered by yaw: {cr_yaw(ct, "TRAIN")}')
```