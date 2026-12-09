HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the pose the policy commands, which never happens with the body frozen.

The fit refutes my guess that a tracking lag explains the over-violent closed loop: adding a second-order lag leaves the validation error essentially unchanged for every joint (for example elbow velocity 0.115 against 0.128 rad/s, shoulder pitch 0.123 against 0.125). The leftover velocity error on the shoulder and elbow joints is about half their signal, so much of their measured motion is not a response to their own commands at all, which suggests they are being shaken by the wrist and forearm oscillation. So each piece matches the logs along the recorded trajectory, yet the closed loop diverges from the robot, and I do not yet know why. Next I will rebuild the closed loop and compare its time course with the recorded one in 1 s windows (action swing per joint, joint velocity swing, fingertip speed) for a goal 1 rollout and for goal 0. Seeing when and in which joints the model departs from the robot should show whether it is a different oscillation mode, a growth in amplitude the real arm cannot follow, or a small-signal instability the robot does not have.

```python
def advance_reference(q, v, goal, requested_speed, max_speed, A, dt):
    cap = np.maximum(np.minimum(requested_speed, max_speed), 0.0); one = np.ones_like(q); zero = np.zeros_like(q)
    sign_v = np.sign(v); pre_d = np.maximum(np.abs(v) - cap, 0.0)/A
    apq = q + (v*pre_d - 0.5*sign_v*A*pre_d**2); apv = np.where(np.abs(v) > cap, sign_v*cap, v)
    diff = goal - (apq + apv*np.abs(apv)/(2.0*A))
    fallback = np.where(apv != 0.0, np.sign(apv), np.where(goal >= apq, one, -one))
    direction = np.where(diff > 0.0, one, np.where(diff < 0.0, -one, fallback))
    distance = direction*(goal - apq); init = direction*apv
    peak = np.sqrt(np.maximum(A*distance + 0.5*init*init, 0.0)); pos = cap > 0.0; phase_peak = np.minimum(peak, cap)
    acc_d = np.maximum(np.where(pos, (phase_peak - init)/A, zero), 0.0); brk_d = np.maximum(np.where(pos, phase_peak/A, zero), 0.0)
    coast_d = np.maximum(np.where(pos & (peak > cap), (distance - (cap*cap - init*init)/(2.0*A) - cap*cap/(2.0*A))/np.where(pos, cap, one), zero), 0.0)
    def consume(q_, v_, rem, dur, acc):
        used = np.minimum(rem, dur); return q_ + v_*used + 0.5*acc*used*used, v_ + acc*used, np.maximum(rem - used, 0.0)
    rem = one*dt
    nq, nv, rem = consume(q, v, rem, pre_d, -sign_v*A); nq, nv, rem = consume(nq, nv, rem, acc_d, direction*A)
    nq, nv, rem = consume(nq, nv, rem, coast_d, zero); nq, nv, rem = consume(nq, nv, rem, brk_d, -direction*A)
    finished = dt >= pre_d + acc_d + coast_d + brk_d
    return np.where(finished, np.where(pos, goal, apq), nq), np.where(finished, zero, nv)
class RefGen:
    def __init__(self, q0, ms=1.2, A=8.0, tau=0.10, b=0.5, dt=0.02, sub=10):
        self.ms, self.A, self.tau, self.b, self.dt, self.sub = ms, A, tau, b, dt, sub
        q0 = np.clip(np.array(q0, float), LO, HI); self.q = q0.copy(); self.v = np.zeros(6); self.desired = q0.copy(); self.goal = q0.copy()
    def _adv(self, q, v, goal, seconds):
        sdt = self.dt/self.sub
        for _ in range(max(1, int(round(seconds/sdt)))):
            q, v = advance_reference(q, v, goal, np.minimum(self.ms, np.abs(goal - q)/self.tau), self.ms, self.A, sdt)
        return q, v
    def step(self, raw):
        self.desired = self.b*self.desired + (1 - self.b)*np.asarray(raw, float); self.goal = np.clip(self.desired, LO, HI)
        self.q, self.v = self._adv(self.q, self.v, self.goal, self.dt); return self.q.copy()
    def predict(self, seconds): return self._adv(self.q.copy(), self.v.copy(), self.goal, seconds)[0]
class HoldGate:
    def __init__(self, er=0.02, xr=0.04, ev=1.0, es=20):
        self.er, self.xr, self.ev, self.es = er, xr, ev, es; self.held = False; self.count = 0; self.ha = None; self.ws = None
    def apply(self, action, dist, rv):
        if self.held:
            if dist > self.xr: self.held, self.count = False, 0
            else: return self.ha.copy()
        a = np.clip(action, -1, 1)
        if dist < self.er and rv < self.ev:
            self.count += 1; self.ws = a.copy() if (self.ws is None or self.count == 1) else self.ws + a
        else: self.count, self.ws = 0, None
        if self.count >= self.es:
            self.held = True; self.ha = self.ws/self.count; self.count, self.ws = 0, None; return self.ha.copy()
        return action
DEAD = np.array([0.04, 0.03, 0.04, 0.03, 0.02, 0.02])
class ArmModelJ:
    def __init__(self, q0, v0, target0, dead=DEAD, D=0.2):
        self.dead = np.array(dead, float)*np.ones(6); self.D = D; self.t0 = np.zeros(6)
        self.q0 = np.array(q0, float); self.v0 = np.array(v0, float); self.q1 = np.array(target0, float); self.cmds = []; self.ptr = np.zeros(6, int)
    def send(self, t, target): self.cmds.append((t, np.array(target, float)))
    def state(self, t):
        for j in range(6):
            while self.ptr[j] < len(self.cmds) and self.cmds[self.ptr[j]][0] + self.dead[j] <= t:
                ts, tgt = self.cmds[self.ptr[j]]; ta = ts + self.dead[j]
                q, v = hermite(self.q0[j], self.v0[j], self.q1[j], self.D, ta - self.t0[j])
                self.t0[j], self.q0[j], self.v0[j], self.q1[j] = ta, float(q), float(v), tgt[j]; self.ptr[j] += 1
        return hermite(self.q0, self.v0, self.q1, self.D, t - self.t0)
BASE_T = np.array([0, 0, 0, 0, 0, 0, 0.006, 0.002, -1.0, 0.006, -0.002, 0.519]); F1X_T = -0.0122
def sim_target(Wd, target_b, q0, v0, act_hist0, ref0=None, sent0=None, T_end=8.0, dead=DEAD, send_every=5, phase=0, dt_send=0.0294, dt_norm=0.02,
               send_off=0.008, traj_D=0.2, look=0.2, base=BASE_T, noise=None, seed=0, hold_gate=True, vel_gain=np.ones(6)):
    rng = np.random.default_rng(seed); target_b = np.array(target_b, float)
    arm = ArmModelJ(q0, v0, q0 if sent0 is None else sent0, dead=dead, D=traj_D); rg = RefGen(q0)
    if ref0 is not None: rg.q, rg.v, rg.desired, rg.goal = [np.array(x, float).copy() for x in ref0]
    gate = HoldGate(); ah = np.array(act_hist0, float).reshape(10, 9).copy(); frames = None; t = 0.0; counter = phase
    log = dict(t=[], q=[], qd=[], a=[], dist=[], speed=[], held=[], sent=[])
    while t < T_end:
        q, qd = arm.state(t); qd = qd*vel_gain
        qm, qdm = (q, qd) if noise is None else (q + rng.uniform(-noise[0], noise[0], 6), qd + rng.uniform(-noise[1], noise[1], 6))
        q7 = np.r_[qm, F1X_T]; tip, J = fk(q7); tipv = J @ np.r_[qdm, 0.0]
        frame = np.r_[q7 - DEFQ, qdm, 0.0, target_b, 5.0*(target_b - tip), tipv]
        frames = np.tile(frame, (6, 1)) if frames is None else np.vstack([frames[1:], frame])
        raw = np.clip(fwd(Wd, np.r_[base, frames.ravel(), ah.ravel()]), -3, 3)
        tt, Jt = fk(np.r_[q, F1X_T]); dist = np.linalg.norm(target_b - tt); speed = np.linalg.norm(Jt @ np.r_[qd, 0.0])
        applied = gate.apply(raw, float(np.linalg.norm(target_b - tip)), float(np.abs(rg.v).max())) if hold_gate else raw
        rg.step(CENTER + np.clip(applied[:6], -1, 1)*HALF); counter += 1; sent = False
        if counter % send_every == 0: arm.send(t + send_off, rg.predict(look) if look > 0 else rg.q.copy()); sent = True
        for kk, vv in zip(['t', 'q', 'qd', 'a', 'dist', 'speed', 'held', 'sent'], [t, q, qd, raw, dist, speed, gate.held, sent]): log[kk].append(vv)
        ah = np.vstack([ah[1:], raw]); t += dt_send if sent else dt_norm
    return {kk: np.array(vv) for kk, vv in log.items()}
def start_from_log(k):
    g = LG[k]; st = g['sent_arm_t']; fs = np.where(np.diff(st) != 0)[0][0] + 1
    return dict(target_b=g['current_target_b'][0], q0=g['arm_q'][0, :6], v0=g['arm_qd'][0, :6], act_hist0=T['obs'][k, 0, 150:240],
                ref0=(g['arm_ref_q'][0], g['arm_ref_v'][0], g['arm_ref_desired'][0], g['arm_ref_goal'][0]), sent0=g['sent_arm'][0], phase=(5 - fs - 1) % 5)
for k in [1, 0]:
    lg = sim_target(Wn, **start_from_log(k), T_end=6.0)
    print(f'--- rollout {k} (goal {int(T["goal_id"][k])}): 1 s windows: MODEL a-std a0..a5 | qd-std | tip speed mean || RECORDED a-std | qd-std | tip speed mean')
    for w in range(6):
        m = (lg['t'] >= w) & (lg['t'] < w + 1); tr = T['t'][k, :LT[k]]; r = (tr >= w) & (tr < w + 1)
        vr = np.linalg.norm(T['obs'][k, :LT[k]][r][:, b5+20:b5+23], axis=1).mean()
        print(f' {w}-{w+1}s  {lg["a"][m][:, :6].std(0).round(3)} | {lg["qd"][m].std(0).round(2)} | {lg["speed"][m].mean():.2f} || {T["actions"][k, :LT[k]][r][:, :6].std(0).round(3)} | {T["obs"][k, :LT[k]][r][:, b5+7:b5+13].std(0).round(2)} | {vr:.2f}')
```