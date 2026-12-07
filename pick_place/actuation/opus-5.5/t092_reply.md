HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The arm therefore moves at ~0.5–0.7× the training speed, and the policy, which reads its low joint_vel as "arriving", closes the gripper too early and above or off the carton, toppling it or pinching weakly.

The release data reveal a second, systematic effect of the slower servo. The policy "throws" the carton: in training it opens at carton y ≈ 0.072 while the hand moves ~9 mm/step, and the carton travels ~10 cm to land at y 0.174, x −0.005. In the target it opens at a similar point (y 0.062) but the hand moves only ~6.8 mm/step and x lags (release x 0.102 vs 0.077). So cartons land at y 0.13, x 0.045: still inside, but with half the margin to the +x edge (0.10). Ep 13 released at x 0.168 and landed outside at 0.202. The policy apparently anticipates carton momentum from its velocity readings. If so, the vel×1.4 rescale should also delay the open command when the hand is slower, which is the physically right direction. To check this, I'll evaluate the original and best_1 a7 on the recorded target and train observations around each recorded release step. I'll also check whether best_1 holds the gripper closed at those steps, and for how many extra steps.

```python
def release_shift(Wd, d_, RI):
    out = []
    obs_ = d_['obs']
    for row in RI:
        e, tr_ = int(row[0]), int(row[1])
        a_o = np.array([policy_x(W, obs_[e, t]) [7] for t in range(tr_-4, min(tr_+4, 500))])
        a_e = np.array([policy_x(Wd, obs_[e, t])[7] for t in range(tr_-4, min(tr_+4, 500))])
        out.append((e, tr_, a_o[4], a_e[4], a_e[5] if len(a_e) > 5 else np.nan, int((a_e[4:] > 0).sum()), row[2], row[10]))
    return pd.DataFrame(out, columns=['e','t_rel','a7_orig@t','a7_b1@t','a7_b1@t+1','b1_close_steps_after','mx','succ'])
best1 = C8['best_1']
rs_tg = release_shift(best1, dtg, RI_tg); rs_tr = release_shift(best1, dtr, RI_tr)
print(rs_tg.round(3).to_string())
print('train: frac b1 keeps closing at orig release t:', round(float((rs_tr['a7_b1@t'] > 0).mean()), 3), ' n=', len(rs_tr))
print('target: frac b1 keeps closing at orig release t:', round(float((rs_tg['a7_b1@t'] > 0).mean()), 3), ' n=', len(rs_tg))
```