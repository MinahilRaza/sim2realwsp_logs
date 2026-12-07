HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall), and its absolute hold height leaves the taller pot's bottom too close to the 10 cm threshold.

The sources confirm how B works: it is a size-proportional vertical re-reading, x' = x + s(x)·S with s = (mean handle z − pot z − 0.06) / 0.014. That makes s = 0 for the training pot (the edit is an identity there) and s = 1 for the target pot, where pot, handle and gripper heights and the matching joint angles are read as their training-pot equivalents. I now want to understand the one remaining weak bin, robot1 at yaw above +40°, at the level of geometry. I will print where robot1's two fingertips sit in the pot frame at touchdown for that bin, for training (original weights, where it is 0.75 clean) and for target under `best_2` (0.06 clean), together with the path of the gripper relative to its handle. If the target fingertip lands on the wider body or rim at a place that is free on the training pot, the cause is the 1.4 cm wider body and a horizontal re-reading proportional to the same size signal s is the principled candidate. If instead the fingertips land on the handle bar exactly as early touchdowns do elsewhere, it is still a timing problem and needs a yaw-aware delay.

```python
import numpy as np
print(_insp.getsource(tips_local)[:1200]); print(_insp.getsource(solid_sd)[:1500]); print(_insp.getsource(g2h_local)[:700])
hi_y = yy >= 40
def tip_report(lab, res, env, b_, m_):
    P_ = res[env]['P']; td_ = res[env]['td'][1]; cl_ = res[env]['clean'][1]
    loc_, eloc_ = tips_local(P_, 1, tip=TIP)
    ii = np.where(m_)[0]
    print(f'--- {lab} {env} r1, yaw>=40 (n={len(ii)}), clean share {cl_[m_].mean():.2f}, b={b_}')
    for i_ in ii[:16]:
        t_ = td_['t'][i_]
        p_ = loc_[i_, t_] * 1000
        sdv_ = solid_sd(loc_[i_, t_][None, :, 0], loc_[i_, t_][None, :, 1], b_)[0] * 1000
        path_ = g2h_local(P_[i_, [0, 8, 16, 24, min(t_, P_.shape[1] - 1)]], 1) * np.array([-1, -1, 1]) * 1000
        print(f'  ep {i_:3d} yaw {yy[i_]:+5.1f} t_touch {t_:3d} clean {int(cl_[i_])} | tipA (x,y) ({p_[0,0]:+6.1f},{p_[0,1]:+6.1f}) sd {sdv_[0]:+5.1f} | tipB ({p_[1,0]:+6.1f},{p_[1,1]:+6.1f}) sd {sdv_[1]:+5.1f} | eef-rel-handle xy at t=0,8,16,24,touch: ' + ' '.join('(%+.0f,%+.0f)' % (q_[0], q_[1]) for q_ in path_))
tip_report('orig', CMP['orig'], 'TRAIN', 0.07, hi_y)
tip_report('best_2', CMP['best_2 (3.03/1.41)'], 'TARGET', 0.084, hi_y)
```