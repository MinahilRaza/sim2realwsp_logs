HYPOTHESIS: The target pot has a larger body (half-size 0.084 m vs 0.07 m; handles 2.8 cm higher and 1.4 cm farther out), and in failures both grippers stall about 2 cm above and 5 cm inside their handle bars (eef z ≈ 0.977 while the handle is at 0.958) with grippers kept open, either because the fingers land on the taller, wider pot rim along the learned approach path or because the network mis-reads the shifted pot/handle heights and stops descending.

The trajectories show a clear stall: in training the gripper passes through "5 cm inside, 3.5 cm above the handle" at step 20 and reaches the bar by step 30, then closes; in target failures both grippers stay at about (inward 0.05, above 0.02) from the handle for the whole episode, the gripper command stays negative (open), and the pot never moves. In target successes robot1 gets down to its handle and robot0 follows later. I now need to separate two explanations: a physical block (the policy keeps commanding descent but the joints do not move because a finger rests on the rim) versus a commanded stop (actions near zero, the policy believes it has arrived). I will look at the arm actions and joint velocities during the stall, estimate the eef Jacobian from data to convert commanded joint steps into intended eef motion, and compare the intended vertical and radial motion with the realised motion. Large sustained commands with no motion would confirm a collision; near-zero or balanced commands would point to a mis-read set point.

```python
# Estimate local eef Jacobian per robot from data: d(eef_pos) ~ J(q) d(q). Use finite differences from the rollouts (model of the data).
def fit_jac_local(obs, r, q_ref, k=4000):
    q = obs[..., F[f'robot{r}_joint_pos']].reshape(-1, 500, 7)
    e = obs[..., F[f'robot{r}_eef_pos']].reshape(-1, 500, 3)
    dq = (q[:, 1:] - q[:, :-1]).reshape(-1, 7); de = (e[:, 1:] - e[:, :-1]).reshape(-1, 3)
    qq = q[:, :-1].reshape(-1, 7)
    dist = np.linalg.norm(qq - q_ref, axis=1)
    nn = np.argsort(dist)[:k]
    J, *_ = np.linalg.lstsq(dq[nn], de[nn], rcond=None)
    return J.T, dist[nn].max()

allobs = np.concatenate([obs_tr, obs_tg], 0)
# stall analysis for failures
print('Target failures, window t=30..100: mean arm action, mean |joint vel|, intended eef step (J * 0.05*a), realised eef step per step')
for i in fail_i:
    for r in (0, 1):
        sl = slice(30, 100)
        q_ref = obs_tg[i, sl, F[f'robot{r}_joint_pos']].mean(0)
        J, md = fit_jac_local(allobs, r, q_ref)
        a = act_tg[i, sl, 8*r:8*r+7]
        vel = obs_tg[i, sl, F[f'robot{r}_joint_vel']]
        intended = (J @ (0.05 * a.mean(0)))
        e = obs_tg[i, :, F[f'robot{r}_eef_pos']]
        realised = (e[100] - e[30]) / 70
        print(f' seed {seeds_tg[i]:2d} r{r} a_mean {a.mean(0)} |a|mean {np.abs(a).mean():.2f} |vel| {np.abs(vel).mean():.3f} intended eef step/step (m) {intended}  realised {realised}  grip {act_tg[i, sl, 8*r+7].mean():+.2f}')

print('\nTRAIN reference: free-space descent window t=12..25, same quantities')
for j in idx[:6]:
    for r in (0, 1):
        sl = slice(12, 25)
        q_ref = obs_tr[j, sl, F[f'robot{r}_joint_pos']].mean(0)
        J, md = fit_jac_local(allobs, r, q_ref)
        a = act_tr[j, sl, 8*r:8*r+7]
        e = obs_tr[j, :, F[f'robot{r}_eef_pos']]
        print(f' seed {j:2d} r{r} a_mean {a.mean(0)} intended {J @ (0.05 * a.mean(0))} realised {(e[25]-e[12])/13}')
```