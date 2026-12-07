HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handles 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy's descent, gripper-closing and hold heights are referenced mostly to its own joint angles, so the open gripper comes down on the raised, wider rim and stalls there, and lifts end with too little clearance.

The exact virtual observations do have training geometry (handles at (0, ±0.155, 0.060) in the pot frame, resting pot z 0.870, handle z 0.930), and on them the original network commands clearly more outward motion in the early approach (robot0 +13 mm instead of +6 mm at steps 0-5, +30 instead of +13 at steps 8-14), but also somewhat stronger descent. Because the descent is feed-forward, I cannot conclude from single-step actions whether the resulting path clears the real rim; that depends on how outward and downward motion accumulate over the first 20-30 steps. To check this offline I need a way to predict the free-space approach path (before any contact) under a modified policy. The joint controller is a critically damped spring on each joint, so the joint response per control step should be a simple linear recurrence in (action, joint velocity); I will fit that recurrence to the recorded free-space steps and check how well it reproduces recorded joint motion, including multi-step open-loop prediction of the recorded training approach. If it reproduces recorded approaches to within a few millimetres over 20 steps, I can use it to compare candidate edits on rim clearance; if not, I will rely on single-step checks only.

```python
# Fit a per-joint linear response model on free-space steps (t<12): q[t+1]-q[t] = c1*d + c2*v ; v[t+1] = c3*v + c4*d ; acc[t+1] = c5*v + c6*d  (d = 0.05*a)
def collect(obs, act, r, sl):
    q = obs[:, :, F[f'robot{r}_joint_pos']]; v = obs[:, :, F[f'robot{r}_joint_vel']]; ac = obs[:, :, F[f'robot{r}_joint_acc']]
    d = 0.05 * act[:, :, 8*r:8*r+7]
    t0, t1 = sl
    return (q[:, t0+1:t1+1] - q[:, t0:t1]).reshape(-1, 7), v[:, t0:t1].reshape(-1, 7), d[:, t0:t1].reshape(-1, 7), v[:, t0+1:t1+1].reshape(-1, 7), ac[:, t0+1:t1+1].reshape(-1, 7), ac[:, t0:t1].reshape(-1, 7)

om = np.sqrt(50.0); T = 0.05; ex = np.exp(-om * T)
print('analytic (critically damped, kp=50): c1=%.4f c2=%.4f c3=%.4f c4=%.4f' % (1 - ex * (1 + om * T), T * ex, (1 - om * T) * ex, om**2 * T * ex))
RESP = {}
for r in (0, 1):
    dq, v, d, vn, an, a0 = [np.concatenate(x) for x in zip(collect(obs_tr, act_tr, r, (0, 12)), collect(obs_tg, act_tg, r, (0, 12)))]
    co = np.zeros((7, 6)); res = np.zeros((7, 3))
    for j in range(7):
        X = np.stack([d[:, j], v[:, j]], 1)
        s1, *_ = np.linalg.lstsq(X, dq[:, j], rcond=None); s2, *_ = np.linalg.lstsq(X, vn[:, j], rcond=None); s3, *_ = np.linalg.lstsq(X, an[:, j], rcond=None)
        co[j] = [s1[0], s1[1], s2[1], s2[0], s3[1], s3[0]]
        res[j] = [np.sqrt(np.mean((X @ s1 - dq[:, j])**2)), np.sqrt(np.mean((X @ s2 - vn[:, j])**2)), np.sqrt(np.mean((X @ s3 - an[:, j])**2))]
    RESP[r] = co
    print(f'robot{r} fitted per joint [c1 c2 c3 c4 c5 c6]:\n', co, '\n  rms residuals [dq (rad), v (rad/s), acc (rad/s2)]:\n', res.T, '\n  rms dq', np.sqrt((dq**2).mean(0)), ' rms acc', np.sqrt((an**2).mean(0)))

# gripper finger response in free space: look at finger qpos/qvel vs command
for r in (0, 1):
    g = obs_tr[:, :, F[f'robot{r}_gripper_qpos']]; gv = obs_tr[:, :, F[f'robot{r}_gripper_qvel']]; cmd = act_tr[:, :, 8*r+7]
    print(f'robot{r} gripper: qpos range', g.min((0, 1)), g.max((0, 1)), ' qvel range', gv.min((0, 1)), gv.max((0, 1)))
    # steps where the gripper is open-ish and commanded to close strongly, before reach
    m = (cmd[:, :-1] > 0.5) & (g[:, :-1, 0] > 0.03)
    print('   closing cmd>0.5 from open: mean d(finger0) per step', (g[:, 1:, 0] - g[:, :-1, 0])[m].mean(), ' n', m.sum(), ' mean qvel next', gv[:, 1:, 0][m].mean())
    m2 = (cmd[:, :-1] < -0.5) & (g[:, :-1, 0] < 0.03)
    print('   opening cmd<-0.5 from closed-ish: mean d(finger0) per step', (g[:, 1:, 0] - g[:, :-1, 0])[m2].mean(), ' n', m2.sum())
```