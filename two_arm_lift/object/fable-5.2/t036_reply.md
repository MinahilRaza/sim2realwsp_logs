HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy starts a saturated, feed-forward shoulder descent at step 0 and relies on it taking about 25 steps to reach the handle bars, the time the feedback-steered joints need to align the gripper; in the target the bars are reached after about 12-15 steps with the gripper still about 5 cm inside the handle bar, so the fingers land on the rim or a bar and stay pressed there; and because grasp and hold heights are regulated from the robot's own joint angles, the pot ends about 2.8 cm lower relative to the success line.

The combination works in the predictor: with the shoulder delay plus the exact perceived-height shift, clean touchdowns on the 100 target starts rise to 85% (robot0) and 75% (robot1), against 24% and 49% for the original policy and 70% and 87% for the original policy in training; the vertical-only shift gives nearly the same (81% and 77%), so the radial part is not needed. The delay alone leaves the training approach intact (69% and 93% clean touchdowns from training starts, only later, at steps 47 and 37). Since the vertical-only shift is proportional to a quantity that is linear in the observations, I can now write it as a weight edit: a rank-one change of W0 in the three columns for pot z and the two handle z values, plus a bias, which adds to every first-layer unit the effect of lowering the perceived gripper heights and joint angles in proportion to the measured pot-size signal. I first need the joint-angle offset that corresponds to a 2.8 cm lower gripper and how constant it is across postures, so I will tabulate the exact inverse-kinematics offsets by phase and the position error made by using one fixed offset.

```python
ez = np.array([0, 0, 1.0])
def dq_z_exact(q, r): return ik_shift(q.astype(float), r, np.broadcast_to(-2 * DB * ez, q.shape[:-1] + (3,))) - q
phases_q = {'home t=0': (obs_tr[:, 0], ), 'approach t=10..25': (obs_tr[:, 10:26:5], ), 'grasp t=35..50': (obs_tr[:, 35:51:5], ), 'lift t=55..90': (obs_tr[tr_s][:, 55:91:7], ), 'hold t=150..': (obs_tr[tr_s][:, 150::50], ),
            'target approach t=0..12': (obs_tg[:, 0:13:4], ), 'target hold (succ) t=300..': (obs_tg[succ_i][:, 300::40], )}
DQ = {}
for r in (0, 1):
    print(f'robot{r}: exact joint offset for a 2.8 cm lower gripper (orientation kept), mean per phase:')
    for k, (O,) in phases_q.items():
        d = dq_z_exact(O[..., F[f'robot{r}_joint_pos']], r).reshape(-1, 7); DQ[(r, k)] = d
        print(f'   {k:28s} mean {d.mean(0).round(4)}  std {d.std(0).round(4)}')
# reference offset: mean over the training phases from approach to hold, equally weighted by phase (not by number of steps)
DQ_REF = {r: np.mean([DQ[(r, k)].mean(0) for k in ('approach t=10..25', 'grasp t=35..50', 'lift t=55..90', 'hold t=150..')], axis=0) for r in (0, 1)}
for r in (0, 1):
    print(f'robot{r}: reference offset {DQ_REF[r].round(4)}')
    for k, (O,) in phases_q.items():
        q = O[..., F[f'robot{r}_joint_pos']].astype(float).reshape(-1, 7)
        p0, R0 = fk_eef(q, r); p1, R1 = fk_eef(q + DQ_REF[r], r)
        err = (p1 - p0) - (-2 * DB * ez)
        ang = np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n', R0, R1) - 1) / 2, -1, 1)))
        print(f'   {k:28s} position error of fixed offset (mm): mean {(err.mean(0) * 1000).round(2)}, rms {np.sqrt((err**2).sum(1).mean()) * 1000:.2f}, max {np.abs(err).max() * 1000:.2f}; orientation change deg mean {ang.mean():.2f}')
# reference sin/cos for the first-order cos/sin terms
QREF = {r: np.mean([phases_q[k][0][..., F[f'robot{r}_joint_pos']].reshape(-1, 7).mean(0) for k in ('approach t=10..25', 'grasp t=35..50', 'lift t=55..90', 'hold t=150..')], axis=0) for r in (0, 1)}
print('reference postures:', QREF[0].round(3), QREF[1].round(3))
```