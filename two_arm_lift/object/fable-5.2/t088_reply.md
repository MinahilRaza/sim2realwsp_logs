HYPOTHESIS: The target pot is larger (body half-size 0.084 vs 0.07 m, handles 2.8 cm higher and 1.4 cm further out), so the policy's fixed-timing shoulder descent lands the open gripper on the rim/bar top before it is horizontally aligned (stall); in addition, at steep positive yaw robot1's outer finger, which hangs beside the 14 cm body in training, lands on top of the wider body.

The fingertip positions settle the question for the weak bin. In training at yaw ≥ 40°, robot1 straddles the side bar with one tip inside the loop at about (x +23, y +116) mm and the other outside at about (+80, +65) mm, which is beside the training body (half-width 70). In the target the same grasp puts the outer tip at about (+80, +69) mm, which is on top of the body (half-width 84), with signed distances of −1 to −15 mm. So this bin is a horizontal-geometry failure, not a timing one, which is why more delay never helped. Before investing in a third component I want real evidence, not only the predictor: I will list all 20 recorded target episodes with their yaw, outcome and per-robot grasp onset, next to the predictor's verdict under the original weights. If the recorded steep-yaw episodes show robot1 failing to grasp (or grasping very late), the mechanism is real and worth fixing; if robot1 grasps there anyway, the predictor's "unclean" is too pessimistic in this bin and I should leave it alone.

```python
import numpy as np
tgD = np.load('/data/target_rollouts.npz', allow_pickle=True)
trD = np.load('/data/train_rollouts.npz', allow_pickle=True)
seeds_ = tgD['seed']; pfs_ = tgD['phase_first_step']; suc_ = tgD['success']
pn_ = [str(x) for x in tgD['phase_names']]
print('phase names', pn_)
O0 = CMP['orig']['TARGET']
print('seed yaw  succ | first step reach0 reach1 grasp0 grasp1 lift success | predictor(orig) r0 clean/t/sd  r1 clean/t/sd | train same seed: grasp0 grasp1 success')
for k_, s_ in enumerate(seeds_):
    s_ = int(s_)
    c0_, c1_ = O0['clean'][0][s_], O0['clean'][1][s_]
    t0x, t1x = O0['td'][0]['t'][s_], O0['td'][1]['t'][s_]
    sd0, sd1 = O0['td'][0]['sd'][s_] * 1000, O0['td'][1]['sd'][s_] * 1000
    ptr = trD['phase_first_step'][s_]
    print(f'{s_:3d} {yy[s_]:+6.1f} {int(suc_[k_])} | {pfs_[k_][0]:4d} {pfs_[k_][1]:4d} {pfs_[k_][2]:4d} {pfs_[k_][3]:4d} {pfs_[k_][4]:4d} {pfs_[k_][5]:4d} | r0 {int(c0_)} t{t0x:3d} sd{sd0:+6.1f}  r1 {int(c1_)} t{t1x:3d} sd{sd1:+6.1f} | train {ptr[2]:4d} {ptr[3]:4d} {ptr[5]:4d} succ {int(trD["success"][s_])}')
# training: outcome by yaw bin (real data), and grasp1 onset
print('TRAIN real outcomes by yaw bin:')
for lo_y, hi_y in bins_y:
    m_y = (yy >= lo_y) & (yy < hi_y)
    p_ = trD['phase_first_step'][m_y]
    print(f'  [{lo_y:+d},{hi_y:+d}) n={m_y.sum():2d} success {trD["success"][m_y].mean():.2f} | grasp0 ever {(p_[:, 2] >= 0).mean():.2f} med {np.median(p_[:, 2][p_[:, 2] >= 0]):.0f} | grasp1 ever {(p_[:, 3] >= 0).mean():.2f} med {np.median(p_[:, 3][p_[:, 3] >= 0]):.0f} | return med {np.median(trD["episode_return"][m_y]):.0f}')
```