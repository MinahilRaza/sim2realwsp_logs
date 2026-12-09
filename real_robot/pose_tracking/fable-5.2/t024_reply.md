HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the pose the policy commands, which never happens with the body frozen.

The reimplemented wrapper path reproduces the logs: the reference state and the sent commands match to 1e-7 in two rollouts and within 7e-4 rad in the third. The timing is regular: the step in which a command is sent lasts about 29 ms and the other four about 20 ms, and the send happens about 8 ms after the state is read. So I now have the exact command path from the robot code plus a data-fitted arm response. Next I will close the loop offline with the original weights: the policy, the wrapper path, the fitted arm response and the observation builder, started from the recorded initial state of several target rollouts. This is a model fitted to the logs, not a physics simulation, and its purpose is a check: if it reproduces the recorded limit cycle (period about 0.21 s, similar action and velocity swings, hold gate never latching) for goals 1-3 and the quiet 0.07 m offset for goal 0, then it is a credible test bed for edits. If it stays stable where the robot oscillated, my explanation of the first cause is incomplete.

```python
def fwd(Wd, x):
    h = x
    for i in range(3):
        z = Wd[f'W{i}'] @ h + Wd[f'b{i}']
        h = np.where(z > 0, z, np.exp(np.minimum(z, 0)) - 1)
    return Wd['W3'] @ h + Wd['b3']
Wn = {k: np.asarray(v, dtype=np.float64) for k, v in W.items()}
xt = T['obs'][1, 100].astype(np.float64)
print('fwd check', np.abs(fwd(Wn, xt) - act_of(W, xt[None])[0]).max())

DEAD = np.array([0.04, 0.03, 0.04, 0.03, 0.02, 0.02])
class ArmModelJ:
    """Per-joint dead time version of the fitted arm response."""
    def __init__(self, q0, v0, target0, dead=DEAD, D=0.2):
        self.dead = np.array(dead, float); self.D = D
        self.t0 = np.zeros(6); self.q0 = np.array(q0, float); self.v0 = np.array(v0, float); self.q1 = np.array(target0, float)
        self.cmds = []; self.ptr = np.zeros(6, int)
    def send(self, t, target): self.cmds.append((t, np.array(target, float)))
    def state(self, t):
        for j in range(6):
            while self.ptr[j] < len(self.cmds) and self.cmds[self.ptr[j]][0] + self.dead[j] <= t:
                ts, tgt = self.cmds[self.ptr[j]]; ta = ts + self.dead[j]
                q, v = hermite(self.q0[j], self.v0[j], self.q1[j], self.D, ta - self.t0[j])
                self.t0[j], self.q0[j], self.v0[j], self.q1[j] = ta, float(q), float(v), tgt[j]
                self.ptr[j] += 1
        return hermite(self.q0, self.v0, self.q1, self.D, t - self.t0)

class HoldGate:
    def __init__(self, enter_radius=0.02, exit_radius=0.04, enter_ref_vel=1.0, enter_steps=20):
        self.er, self.xr, self.ev, self.es = enter_radius, exit_radius, enter_ref_vel, enter_steps
        self.held = False; self.count = 0; self.held_action = None; self.window_sum = None
    def apply(self, action, dist, ref_vel_max):
        if self.held:
            if dist > self.xr: self.held, self.count = False, 0
            else: return self.held_action.copy()
        calm = dist < self.er and ref_vel_max < self.ev
        a = np.clip(action, -1, 1)
        if calm:
            self.count += 1
            self.window_sum = a.copy() if (self.window_sum is None or self.count == 1) else self.window_sum + a
        else:
            self.count, self.window_sum = 0, None
        if self.count >= self.es:
            self.held = True; self.held_action = self.window_sum/self.count; self.count, self.window_sum = 0, None
            return self.held_action.copy()
        return action

BASE_T = np.array([0, 0, 0, 0, 0, 0, 0.006, 0.002, -1.0, 0.006, -0.002, 0.519])
F1X_T = -0.0122

def sim_target(Wd, target_b, q0, v0, act_hist0, ref0=None, sent0=None, T_end=8.0, dead=DEAD, send_every=5, phase=0,
               dt_send=0.0294, dt_norm=0.0200, send_off=0.008, traj_D=0.2, look=0.2, base=BASE_T, noise=None, rng=None, hold_gate=True):
    """Closed loop: policy -> robot wrapper path (exact code) -> fitted arm response -> observation."""
    target_b = np.array(target_b, float)
    arm = ArmModelJ(q0, v0, q0 if sent0 is None else sent0, dead=dead, D=traj_D)
    rg = RefGen(q0)
    if ref0 is not None: rg.q, rg.v, rg.desired, rg.goal = [np.array(x, float).copy() for x in ref0]
    gate = HoldGate(); ah = np.array(act_hist0, float).reshape(10, 9).copy(); frames = None
    t = 0.0; counter = phase; log = dict(t=[], q=[], qd=[], a=[], dist=[], speed=[], held=[], sent=[])
    while t < T_end:
        q, qd = arm.state(t)
        qm, qdm = (q, qd) if noise is None else (q + rng.uniform(-noise[0], noise[0], 6), qd + rng.uniform(-noise[1], noise[1], 6))
        q7 = np.r_[qm, F1X_T]; tip, J = fk(q7)
        tipv = J @ np.r_[qdm, 0.0]
        frame = np.r_[q7 - DEFQ, qdm, 0.0, target_b, 5.0*(target_b - tip), tipv]
        frames = np.tile(frame, (6, 1)) if frames is None else np.vstack([frames[1:], frame])
        obs = np.r_[base, frames.ravel(), ah.ravel()]
        raw = np.clip(fwd(Wd, obs), -3, 3)
        tip_true, Jt = fk(np.r_[q, F1X_T]); dist = np.linalg.norm(target_b - tip_true); speed = np.linalg.norm(Jt @ np.r_[qd, 0.0])
        applied = gate.apply(raw, float(np.linalg.norm(target_b - tip)), float(np.abs(rg.v).max())) if hold_gate else raw
        rg.step(CENTER + np.clip(applied[:6], -1, 1)*HALF)
        counter += 1; sent = False
        if counter % send_every == 0:
            arm.send(t + send_off, rg.predict(look) if look > 0 else rg.q.copy()); sent = True
        for kk, vv in zip(['t', 'q', 'qd', 'a', 'dist', 'speed', 'held', 'sent'], [t, q, qd, raw, dist, speed, gate.held, sent]): log[kk].append(vv)
        ah = np.vstack([ah[1:], raw])
        t += dt_send if sent else dt_norm
    return {kk: np.array(vv) for kk, vv in log.items()}

def success_metrics(lg, T_end=8.0):
    m = lg['t'] >= lg['t'][-1] - 1.0
    return dict(dmax=lg['dist'][m].max(), dmean=lg['dist'][m].mean(), vmax=lg['speed'][m].max(), vmean=lg['speed'][m].mean(),
                ok=bool((lg['dist'][m] < 0.05).all() and (lg['speed'][m] < 0.20).all()), held=float(lg['held'][m].mean()))

print('ORIGINAL policy, closed loop with the wrapper path + fitted arm response, started from recorded initial states')
print(' k goal | model: last 1 s of 8 s: d mean/max, v mean/max, a-std(a2,a3,a4,a5), qd-std wr1 | recorded tail: d mean, v mean, a-std, qd-std wr1')
for k in [0, 1, 2, 3, 5, 6, 7]:
    g = LG[k]; n = LT[k]
    st = g['sent_arm_t']; first_send = np.where(np.diff(st) != 0)[0][0] + 1
    lg = sim_target(Wn, g['current_target_b'][0], g['arm_q'][0, :6], g['arm_qd'][0, :6], T['obs'][k, 0, 150:240],
                    ref0=(g['arm_q'][0, :6], g['arm_qd'][0, :6]*0, g['arm_ref_desired'][0], g['arm_ref_goal'][0]), sent0=g['sent_arm'][0], phase=(5 - first_send - 1) % 5)
    m = success_metrics(lg); tail = lg['t'] >= lg['t'][-1] - 3.0
    n2 = min(n, 400); s0 = max(60, n2 - 150)
    d_rec = np.linalg.norm(T['obs'][k, s0:n2, b5+17:b5+20], axis=1)/5; v_rec = np.linalg.norm(T['obs'][k, s0:n2, b5+20:b5+23], axis=1)
    print(f'{k:2d} g{int(T["goal_id"][k])} | {m["dmean"]:.3f}/{m["dmax"]:.3f}  {m["vmean"]:.3f}/{m["vmax"]:.3f}  {lg["a"][tail][:, 2:6].std(0).round(3)} {lg["qd"][tail][:, 5].std():.2f} ok={m["ok"]} held={m["held"]:.1f} '
          f'| {d_rec.mean():.3f} {v_rec.mean():.3f} {T["actions"][k, s0:n2, 2:6].std(0).round(3)} {T["obs"][k, s0:n2, b5+12].std():.2f}')
```