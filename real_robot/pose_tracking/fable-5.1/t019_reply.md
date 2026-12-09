HYPOTHESIS: the real arm follows the wrapper's reference as a first-order lag with tau ≈ 0.10–0.25 s (el1 0.25, wr0 0.15, wr1 0.12) instead of the stiff sim PD tracking (tau 0.03–0.05 s), and this slower, phase-lagging plant turns the policy's near-goal position/velocity feedback into a 4.6 Hz limit cycle

The parametric fit gives a clear plant difference: per-joint first-order time constants of 0.10–0.25 s on the robot versus 0.03–0.08 s in training (dead time 0 in both). To check that this difference is sufficient to explain the failure, I build a closed-loop surrogate (not a physics simulator): the exact wrapper code for the action filter, reference generator, hold gate and fingertip kinematics, plus a per-joint first-order lag for the joint tracking, with the policy network in the loop, started from the recorded first observation of each target rollout. If the surrogate with the robot's taus reproduces the limit cycle (speed 0.3–0.8 m/s, ~4–5 Hz, distance ~0.04–0.07 m) while the same surrogate with the training taus settles like the training rollouts, the mechanism is confirmed and I have a tool to predict the effect of weight edits.

```python
import importlib.util, sys
sys.path.insert(0,'/data/robot_code')
spec = importlib.util.spec_from_file_location('wrap', '/data/robot_code/spot_arm_pose_reach_policy_wrapper.py')
wrap = importlib.util.module_from_spec(spec); spec.loader.exec_module(wrap)
FK = wrap.arm_fingertip_kinematics
LOW = wrap.ARM_SOFT_LIMITS_LOWER.astype(np.float64); UP = wrap.ARM_SOFT_LIMITS_UPPER.astype(np.float64)
CENTER = 0.5*(LOW+UP); HALF = 0.5*(UP-LOW)
DEFAULT7 = wrap.ARM_DEFAULT_QPOS.astype(np.float64)
TAU_T = np.array([0.10,0.20,0.10,0.25,0.15,0.12])   # fitted real arm (first-order)
TAU_R = np.array([0.04,0.08,0.05,0.03,0.03,0.03])   # fitted sim arm

def rollout_surrogate(Wts, obs0, q0_7, qd0_7, ref_init, tau, goal_b, n_steps=400, hold_gate=True, vel_gain=0.9,
                      body_pose=(0.006,0.002,0.519), seed=0, obs_noise=False):
    """Closed-loop surrogate: policy + wrapper filter/ref-gen/hold gate + first-order joint lag. Returns dict of traces."""
    rng = np.random.default_rng(seed)
    ref = wrap.ArmReferenceGenerator(LOW, UP, dt=0.02)
    ref.reset(ref_init['q']); ref.v = ref_init['v'].copy(); ref.desired = ref_init['desired'].copy(); ref.goal = np.clip(ref.desired, LOW, UP)
    hold = wrap.HoldGate(enabled=hold_gate, dt=0.02)
    obs = obs0.astype(np.float64).copy()
    q = q0_7.astype(np.float64).copy(); qd = qd0_7.astype(np.float64).copy()
    dist_tr=[]; spd_tr=[]; act_tr=[]; q_tr=[]; held_tr=[]
    for t in range(n_steps):
        out = policy_forward(Wts, obs[None].astype(np.float32))[-1][0]
        raw = np.clip(out, -3, 3)
        tip, Jc = FK(q)
        dist = float(np.linalg.norm(goal_b - tip))
        applied = hold.apply(raw.copy(), dist, float(np.max(np.abs(ref.v))), 0, True)
        a = np.clip(applied[:6], -1, 1)
        arm_des = CENTER + a*HALF
        rq = ref.step(arm_des)
        # plant: first-order lag toward ref
        q_new6 = q[:6] + (0.02/tau)*(rq - q[:6])
        qd6 = (q_new6 - q[:6])/0.02 * vel_gain
        q[:6] = q_new6; qd[:6] = qd6; qd[6] = 0.0
        # next observation
        tip, Jc = FK(q)
        tipv = Jc @ qd
        err5 = 5*(goal_b - tip)
        qobs = q - DEFAULT7; qdobs = qd.copy()
        if obs_noise:
            qobs = qobs + rng.uniform(-0.005,0.005,7); qdobs = qdobs + rng.uniform(-0.05,0.05,7)
        frame = np.concatenate([qobs, qdobs, goal_b, err5, tipv])
        hist = obs[12:150].reshape(6,23); hist = np.concatenate([hist[1:], frame[None]],0)
        ah = obs[150:240].reshape(10,9); ah = np.concatenate([ah[1:], raw[None]],0)
        obs = np.concatenate([np.zeros(6), [0,0,-1.0], body_pose, hist.ravel(), ah.ravel()])
        dist_tr.append(np.linalg.norm(goal_b - tip)); spd_tr.append(np.linalg.norm(tipv)); act_tr.append(raw); q_tr.append(q.copy()); held_tr.append(hold.held)
    dist_tr=np.array(dist_tr); spd_tr=np.array(spd_tr)
    last = slice(n_steps-50, n_steps)
    succ = bool(np.all(dist_tr[last]<0.05) and np.all(spd_tr[last]<0.20))
    return dict(dist=dist_tr, spd=spd_tr, act=np.array(act_tr), q=np.array(q_tr), held=np.array(held_tr), success=succ)

def target_init(e):
    d = logs[e]; o0 = tg['obs'][e,0]
    q0 = np.array([d[f'arm_q[{j}]'][0] for j in range(7)]); qd0 = np.array([d[f'arm_qd[{j}]'][0] for j in range(7)])
    des0 = np.array([d[f'policy_arm_des[{j}]'][0] for j in range(6)]); desired0 = np.array([d[f'arm_ref_desired[{j}]'][0] for j in range(6)])
    desired_prev = 2*desired0 - des0
    # ref state before step 0: approximate by values at step 0 (after update) minus one step of velocity
    rq0 = np.array([d[f'arm_ref_q[{j}]'][0] for j in range(6)]); rv0 = np.array([d[f'arm_ref_v[{j}]'][0] for j in range(6)])
    ref_init = dict(q=rq0 - rv0*0.02, v=rv0, desired=desired_prev)
    goal_b = o0[OBS_FIELDS['hist5_target_b']].astype(np.float64)
    return o0, q0, qd0, ref_init, goal_b

W = current_weights()
print("Surrogate on target initial states, with target taus vs training taus:")
for e in range(20):
    o0,q0,qd0,ri,gb = target_init(e)
    rT = rollout_surrogate(W, o0, q0, qd0, ri, TAU_T, gb)
    rR = rollout_surrogate(W, o0, q0, qd0, ri, TAU_R, gb)
    L = tg['length'][e]; dreal = logs[e]['dist_tip_goal'][:L]; sreal = np.linalg.norm(tg['obs'][e,:L,OBS_FIELDS['hist5_tip_vel']],axis=1)
    print(f"r{e} g{tg['goal_id'][e]} REAL: dmin {dreal.min():.3f} last50 d {dreal[-50:].mean():.3f} spd {sreal[-50:].mean():.2f} | "
          f"SUR-tauT: succ {rT['success']} dmin {rT['dist'].min():.3f} last d {rT['dist'][-50:].mean():.3f} spd {rT['spd'][-50:].mean():.2f} held {rT['held'][-1]} | "
          f"SUR-tauR: succ {rR['success']} d {rR['dist'][-50:].mean():.3f} spd {rR['spd'][-50:].mean():.2f} held {rR['held'][-1]}")
```