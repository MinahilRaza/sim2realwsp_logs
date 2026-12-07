HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing that ends only near/at the bar, so with the raised rim the fingertips reach rim level ~12 steps earlier than in training while the gripper is still over the pot wall, hook on it, and the arm wedges.

Acceleration ≈ 0.65·Δv/dt fits the recorded channel well and perturbs actions by only ~0.06 when substituted, and a first-order finger lag (target 0.028−0.020·a, rate 0.094/step) is adequate. I now assemble the full surrogate (impedance joint dynamics, FK positions and quaternions with the fitted fixed offsets, finger lag, static pot) and validate it by re-simulating training episodes from the recorded initial observation with the unedited policy: if the simulated eef arcs match the recorded ones to within ~1 cm for the first ~25 steps (free motion before contact), the surrogate is trustworthy for comparing candidate edits on the approach geometry in both environments.

```python
Rz_eef = Rot.from_rotvec([0,0,-0.786]); Rz_site = Rot.from_rotvec([0,0,-2.357])
def make_obs(static, q, v, vprev, fq, fqprev):
    o = np.zeros(119, dtype=np.float64); o[:13]=static[:13]
    for r in (0,1):
        T = fk_T(q[r], r); eef = (T@np.array([0,0,0.0965,1]))[:3]; Rm = Rot.from_matrix(T[:3,:3])
        hs = F['handle0_xpos'] if r==0 else F['handle1_xpos']; gs = F['gripper0_to_handle0'] if r==0 else F['gripper1_to_handle1']
        o[gs] = static[hs]-eef
        o[F[f'robot{r}_joint_pos']]=q[r]; o[F[f'robot{r}_joint_pos_cos']]=np.cos(q[r]); o[F[f'robot{r}_joint_pos_sin']]=np.sin(q[r])
        o[F[f'robot{r}_joint_vel']]=v[r]; o[F[f'robot{r}_joint_acc']]=0.65*(v[r]-vprev[r])/dt
        o[F[f'robot{r}_eef_pos']]=eef; o[F[f'robot{r}_eef_quat']]=(Rm*Rz_eef).as_quat(); o[F[f'robot{r}_eef_quat_site']]=(Rm*Rz_site).as_quat()
        o[F[f'robot{r}_gripper_qpos']]=[fq[r],-fq[r]]; o[F[f'robot{r}_gripper_qvel']]=[0.88*(fq[r]-fqprev[r])/dt, -0.88*(fq[r]-fqprev[r])/dt]
    return o
def surrogate_rollout(Wp, o0, T=60, obs_hook=None):
    static=o0[:13].copy()
    q=np.array([o0[F['robot0_joint_pos']], o0[F['robot1_joint_pos']]]); v=np.array([o0[F['robot0_joint_vel']], o0[F['robot1_joint_vel']]])
    vprev=v.copy(); fq=np.array([o0[F['robot0_gripper_qpos']][0], o0[F['robot1_gripper_qpos']][0]]); fqprev=fq.copy()
    obs_list=[]; act_list=[]
    for t in range(T):
        o = make_obs(static,q,v,vprev,fq,fqprev)
        if t==0: o = o0.copy()   # exact initial observation
        if obs_hook is not None: o = obs_hook(o)
        a = policy_act(Wp, o[None])[0]
        obs_list.append(o); act_list.append(a)
        qn=q.copy(); vn=v.copy()
        for r in (0,1):
            ar = a[:7] if r==0 else a[8:15]
            for j in range(7): qn[r,j], vn[r,j] = step_joint(q[r,j], v[r,j], ar[j])
        ag = np.array([a[7],a[15]]); fqn = np.clip(fq + 0.094*((0.0277-0.0202*ag)-fq), 0, 0.04)
        vprev, v, q, fqprev, fq = v, vn, qn, fq, fqn
    return np.array(obs_list), np.array(act_list)
# validate on training episodes
for e in [0,3,9,12,20]:
    Os, As = surrogate_rollout(Wd, O_tr[e,0].astype(np.float64), T=40)
    errs=[np.linalg.norm(Os[t,F['robot0_eef_pos']]-O_tr[e,t,F['robot0_eef_pos']]) for t in [5,10,15,20,25,30,35]]
    errs1=[np.linalg.norm(Os[t,F['robot1_eef_pos']]-O_tr[e,t,F['robot1_eef_pos']]) for t in [5,10,15,20,25,30,35]]
    print(f'ep {e}: eef0 err (mm) at t=5..35: {np.round(np.array(errs)*1000,1)} | eef1: {np.round(np.array(errs1)*1000,1)} | sim rel0 t=25 {np.round(rel_in_handle_frame(Os[25],0)*1000,0)} rec {np.round(rel_in_handle_frame(O_tr[e,25],0)*1000,0)}')
```