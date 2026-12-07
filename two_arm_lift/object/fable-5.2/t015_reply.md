HYPOTHESIS: The target pot is larger (body half-size 0.084 m vs 0.07 m; rim and handle bars 2.8 cm higher, handles 1.4 cm farther from the centre), while the policy descends feed-forward along a path timed in absolute robot coordinates, so its open fingers reach the height of the rim and bar tops about 15 steps too early, before horizontal alignment is finished, land on top of the rim or a bar and stay pressed there; the absolute hold height also leaves too little lift clearance.

The calibration is consistent: in the stalled target episodes the lower finger pad centre sits 0.9-1.2 cm above the rim/bar top (10 of 13 stalled cases between +0.009 and +0.012), so the fingertip extends about 1 cm below the pad centre and the fingers are resting on top of solid parts, sometimes the rim, sometimes the main bar or a side bar. Since the free gap between the wall and the main bar is only 8 cm, the same as the finger opening, the gripper has to arrive with its fingers straddling a bar, which needs centimetre-level horizontal alignment at the moment it reaches bar-top height. I will now build the free-space predictor (joint recurrence, kinematics, rebuilt observations, pot held still, gripper state held) and validate it by replaying the original policy from recorded initial states: predicted versus recorded gripper paths up to step 25 in training and up to step 14 in the target. Good agreement means I can use it to ask where the fingers are when they reach bar-top height under any candidate edit.

```python
Rsite = rotz(-90.0)
def build_obs(pot19, st):
    """pot19: [N,19] pot/handle fields (g2h recomputed); st: dict per robot r -> (q, v, acc, grip4, qsign)"""
    N = pot19.shape[0]; o = np.zeros((N, 119)); o[:, :13] = pot19[:, :13]
    for r in (0, 1):
        q, v, ac, g4, prevq = st[r]
        p, R7w = fk_eef(q, r); Re = R7w @ Rtool
        qe = mat_to_quat(Re); sgn = np.sign((qe * prevq).sum(-1, keepdims=True)); sgn[sgn == 0] = 1; qe = qe * sgn
        qs = mat_to_quat(Re @ Rsite); qs = qs * np.where(qs[:, 3:4] < 0, -1.0, 1.0)
        o[:, F[f'robot{r}_joint_pos']] = q; o[:, F[f'robot{r}_joint_pos_cos']] = np.cos(q); o[:, F[f'robot{r}_joint_pos_sin']] = np.sin(q)
        o[:, F[f'robot{r}_joint_vel']] = v; o[:, F[f'robot{r}_joint_acc']] = ac; o[:, F[f'robot{r}_eef_pos']] = p
        o[:, F[f'robot{r}_eef_quat']] = qe; o[:, F[f'robot{r}_eef_quat_site']] = qs
        o[:, F[f'robot{r}_gripper_qpos']] = g4[:, :2]; o[:, F[f'robot{r}_gripper_qvel']] = g4[:, 2:]
        o[:, F[f'gripper{r}_to_handle{r}']] = o[:, F[f'handle{r}_xpos']] - p
        st[r] = (q, v, ac, g4, qe)
    return o

def free_rollout(act_fn, obs0, n_steps):
    """contact-free prediction: act_fn(obs)->actions [N,16]; returns predicted obs [N,n_steps+1,119] and actions"""
    pot19 = obs0[:, :19].copy(); st = {}
    for r in (0, 1):
        g4 = np.concatenate([obs0[:, F[f'robot{r}_gripper_qpos']], 0 * obs0[:, F[f'robot{r}_gripper_qvel']]], 1)
        st[r] = (obs0[:, F[f'robot{r}_joint_pos']].copy(), obs0[:, F[f'robot{r}_joint_vel']].copy(), obs0[:, F[f'robot{r}_joint_acc']].copy(), g4, obs0[:, F[f'robot{r}_eef_quat']].copy())
    O, A = [], []
    for t in range(n_steps + 1):
        o = build_obs(pot19, st); a = np.clip(act_fn(o), -1, 1); O.append(o); A.append(a)
        for r in (0, 1):
            q, v, ac, g4, qe = st[r]; d = 0.05 * a[:, 8*r:8*r+7]; c = RESP[r]
            st[r] = (q + c[:, 0] * d + c[:, 1] * v, c[:, 2] * v + c[:, 3] * d, c[:, 4] * v + c[:, 5] * d, g4, qe)
    return np.stack(O, 1), np.stack(A, 1)

orig_fn = lambda o: policy_act(W_orig, o)
# t=0 reconstruction check
o0 = build_obs(obs_tr[:, 0, :19].copy(), {r: (obs_tr[:, 0, F[f'robot{r}_joint_pos']], obs_tr[:, 0, F[f'robot{r}_joint_vel']], obs_tr[:, 0, F[f'robot{r}_joint_acc']],
               np.concatenate([obs_tr[:, 0, F[f'robot{r}_gripper_qpos']], obs_tr[:, 0, F[f'robot{r}_gripper_qvel']]], 1), obs_tr[:, 0, F[f'robot{r}_eef_quat']]) for r in (0, 1)})
print('t=0 rebuilt obs vs recorded: max abs diff in normalised units:', np.abs(normalize(o0) - normalize(obs_tr[:, 0])).max())

P_tr, PA_tr = free_rollout(orig_fn, obs_tr[:, 0], 40)
P_tg, PA_tg = free_rollout(orig_fn, obs_tg[:, 0], 40)
for name, P, rec in (('train', P_tr, obs_tr), ('target', P_tg, obs_tg)):
    for r in (0, 1):
        err = np.linalg.norm(P[:, :, F[f'robot{r}_eef_pos']] - rec[:, :41, F[f'robot{r}_eef_pos']], axis=-1) * 1000
        print(f'{name} robot{r}: predicted-vs-recorded eef error (mm), median / 90% over episodes at t=5,10,15,20,25,30,40:',
              [f'{np.median(err[:, t]):.1f}/{np.percentile(err[:, t], 90):.1f}' for t in (5, 10, 15, 20, 25, 30, 40)])
print('eef0 z at t=0 (train): mean', obs_tr[:, 0, 56].mean(), ' std', obs_tr[:, 0, 56].std(), ' eef1 z', obs_tr[:, 0, 106].mean())
loc0, e0 = tips_local(obs_tr[:, 0], 0); print('home eef0 in pot frame (train, mirrored so own handle at +y): median', np.median(e0, 0), ' robot1:', np.median(tips_local(obs_tr[:, 0], 1)[1], 0))
```