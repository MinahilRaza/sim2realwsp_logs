HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold.

The tool sources are intact: `eval_cand` rolls the free-space predictor from 100 target starts and 100 training starts and reports the share of clean touchdowns per robot. I will re-score four weight sets with it in a single run: original, B alone, `best_1` (gammas 3.03 / 1.97) and `best_2` (3.03 / 1.41), plus the unexplained `g_final` pair (2.64 / 1.22). I will also split robot1's clean share by initial pot yaw, because my notes say r1's weak bin is steep positive yaw and that more gamma there does not help while hurting training. If `best_2` is at least as good as `best_1` on target and better on training, the r1 reduction is justified and it stays as the submission. If `best_2` loses on target, I revert to `best_1`.

```python
import time
t0_ = time.time()
W_g2 = make_AB(1.0, g=g_final)
CMP = {}
for nm_, Wx_ in [('orig', W_orig), ('B only', W_B), ('best_1 (3.03/1.97)', W_final1), ('best_2 (3.03/1.41)', W_final2), ('g_final (2.64/1.22)', W_g2)]:
    CMP[nm_] = eval_cand(nm_, Wx_)
    print('     elapsed %.0f s' % (time.time() - t0_))
# yaw split for robot1 and robot0
def _yaw_split(res, env, yaw):
    out_ = []
    for lo_y, hi_y in [(-61, -20), (-20, 20), (20, 61)]:
        m_y = (yaw >= lo_y) & (yaw < hi_y)
        out_.append('yaw[%+d,%+d) n=%d: r0 %.2f r1 %.2f both %.2f' % (lo_y, hi_y, m_y.sum(), res[env]['clean'][0][m_y].mean(), res[env]['clean'][1][m_y].mean(), (res[env]['clean'][0] & res[env]['clean'][1])[m_y].mean()))
    return ' | '.join(out_)
try:
    yT = np.asarray(yaw0tr); yR = np.asarray(yaw0tr)
    print('yaw arrays: yaw0', np.shape(yaw0), 'yaw0tr', np.shape(yaw0tr), 'range', float(np.min(yaw0tr)), float(np.max(yaw0tr)))
    for nm_ in CMP:
        print(f'{nm_:22s} TARGET {_yaw_split(CMP[nm_], "TARGET", yT)}')
        print(f'{nm_:22s} TRAIN  {_yaw_split(CMP[nm_], "TRAIN", yR)}')
except Exception as ex_:
    print('yaw split failed:', ex_)
```