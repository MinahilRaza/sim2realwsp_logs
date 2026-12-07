HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m), so its handles and rim sit about 2.8 cm higher and 1.4 cm further out and its body is 2.8 cm wider; the policy's approach is one fixed diagonal motion timed for the training geometry, so it reaches bar-top height while still about 5 cm inside the handle, lands a finger on the rim or bar top and stalls (pressing harder than it would in training, because its shoulder command also depends on absolute height); at steep positive yaw robot1's learned grasp spot beside the pot body is additionally blocked by the wider body; and the absolute hold height leaves a thinner lift margin.

Run 69 calibrated the crude contact predictor on the original policy. For the 20 recorded target seeds it predicts robot0 entering the handle in 8 (recorded grasps: 11) and robot1 in 15 (recorded: 15), with per-episode agreement of 0.75 and 0.80. In training it predicts 0.73 and 0.94 against recorded 0.95 and 0.96. It is therefore conservative for robot0, because it treats a resting finger as immovable and misses the sliding self-corrections seen in training, but it ranks cases sensibly and gives a usable lower-bound comparison that includes lift-off-and-retry behaviour. Over all 100 target starts it predicts the original policy gets both arms in for only 29%. Now I run the same model for B alone, the saved edit, and the delay at x0.85 and x1.15, in both environments. The saved edit is supported if it clearly raises the "both entered" share in the target above 0.29 without lowering training below 0.71, and if x0.85 and x1.15 give similar values (a wide window). If B alone does as well as A+B here, the delay component would be unnecessary risk.

```python
CR['B'] = contact_eval('B only', W_B)
CR['AB1.0'] = contact_eval('saved edit B + A x1.0', W_final1)
CR['AB0.85'] = contact_eval('B + A x0.85', make_AB(0.85))
CR['AB1.15'] = contact_eval('B + A x1.15', make_AB(1.15))
W_Aonly = {k: v.copy() for k, v in W_orig.items()}
W_Aonly['W2'] = W_final1['W2'].copy(); W_Aonly['b2'] = W_final1['b2'].copy()
CR['A1.0'] = contact_eval('A x1.0 without B', W_Aonly)
def cr_yaw(C, env='TARGET'):
    out = []
    for lo_, hi_ in ybins:
        m_ = (yr_tr >= lo_) & (yr_tr < hi_)
        out.append(f'[{lo_:+d},{hi_:+d}) r0 {np.mean(C[env]["t_enter"][0][m_] >= 0):.2f} r1 {np.mean(C[env]["t_enter"][1][m_] >= 0):.2f}')
    return ' | '.join(out)
for k in ('orig', 'B', 'AB1.0'):
    print(f'{k:7s} TARGET by yaw: {cr_yaw(CR[k])}')
    print(f'{k:7s} TRAIN  by yaw: {cr_yaw(CR[k], "TRAIN")}')
# retries: among arms that were blocked at least once, share that still entered (lift-off and retry), and time
for k in ('orig', 'B', 'AB1.0'):
    for env in ('TARGET', 'TRAIN'):
        line = f'{k:7s} {env}: '
        for r in (0, 1):
            C = CR[k][env]; bl = C['n_block'][r] > 0; en = C['t_enter'][r] >= 0
            line += f'r{r} blocked at least once {bl.mean():.2f}, of those entered later {np.mean(en[bl]) if bl.any() else np.nan:.2f} (t med {np.median(C["t_enter"][r][bl & en]) if (bl & en).any() else np.nan:.0f}) | '
        print(line)
```