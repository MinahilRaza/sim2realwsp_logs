HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the pose the policy commands, which never happens with the body frozen.

The regression identifies the mismatch: in the reach phase all six joints follow the model with slope 1.00-1.06 and correlation 0.97-0.99, but in the hold phase the shoulder pitch follows with a slope of only 0.36 (correlation 0.79), while the other five stay at 0.92-1.13. So the real shoulder pitch responds to large slow commands but passes only about a third of the small fast ones, which is amplitude-dependent behaviour such as play or compliance in that joint, not a linear lag. The sent command for that joint changes by a median of 0.036 rad between sends in the hold phase. I will add this to the arm response as a play of about 0.012 rad on the shoulder pitch (output follows the planned position only once it moves beyond the play) and rerun the closed loop with the original weights. If this reproduces the robot (sustained oscillation of similar size at goals 1-3, hold gate never latching, and a quiet arm at goal 0), the model becomes usable as a test bed; I will still keep the ideal-shoulder version as a pessimistic variant.

```python
class ArmModelB(ArmModelJ):
    """Fitted arm response with play (backlash) on selected joints: output follows the planned position only beyond +-play."""
    def __init__(self, q0, v0, target0, dead=DEAD, D=0.2, play=np.array([0, 0.012, 0, 0, 0, 0.0])):
        super().__init__(q0, v0, target0, dead=dead, D=D); self.play = np.array(play, float); self.out = np.array(q0, float); self.tprev = None; self.vout = np.array(v0, float)
    def state(self, t):
        q, v = super().state(t)
        new = np.clip(self.out, q - self.play, q + self.play)
        if self.tprev is not None and t > self.tprev: self.vout = np.where(self.play > 0, (new - self.out)/(t - self.tprev), v)
        self.out = new; self.tprev = t
        return self.out.copy(), self.vout.copy()

def sim_target(Wd, target_b, q0, v0, act_hist0, ref0=None, sent0=None, T_end=8.0, dead=DEAD, send_every=5, phase=0, dt_send=0.0294, dt_norm=0.02,
               send_off=0.008, traj_D=0.2, look=0.2, base=BASE_T, noise=None, seed=0, hold_gate=True, play=(0, 0.012, 0, 0, 0, 0)):
    rng = np.random.default_rng(seed); target_b = np.array(target_b, float)
    arm = ArmModelB(q0, v0, q0 if sent0 is None else sent0, dead=dead, D=traj_D, play=play); rg = RefGen(q0)
    if ref0 is not None: rg.q, rg.v, rg.desired, rg.goal = [np.array(x, float).copy() for x in ref0]
    gate = HoldGate(); ah = np.array(act_hist0, float).reshape(10, 9).copy(); frames = None; t = 0.0; counter = phase
    log = dict(t=[], q=[], qd=[], a=[], dist=[], speed=[], held=[], sent=[])
    while t < T_end:
        q, qd = arm.state(t)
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
def tail_metrics(lg, T_end=None):
    te = lg['t'][-1] if T_end is None else T_end; m = (lg['t'] >= te - 1.0) & (lg['t'] <= te)
    return dict(dmean=lg['dist'][m].mean(), dmax=lg['dist'][m].max(), vmean=lg['speed'][m].mean(), vmax=lg['speed'][m].max(),
                ok=bool((lg['dist'][m] < 0.05).all() and (lg['speed'][m] < 0.20).all()), held=float(lg['held'][m].mean()), astd=lg['a'][m][:, :6].std(0), qdstd=lg['qd'][m].std(0))

print('ORIGINAL policy, closed loop with play 0.012 rad on sh1. Last 1 s of 8 s (model) vs recorded tail')
for k in [0, 1, 2, 3, 4, 5, 6, 7, 13, 18]:
    lg = sim_target(Wn, **start_from_log(k)); m = tail_metrics(lg)
    n2 = min(LT[k], 400); s0 = max(60, n2 - 100)
    d_rec = np.linalg.norm(T['obs'][k, s0:n2, b5+17:b5+20], axis=1)/5; v_rec = np.linalg.norm(T['obs'][k, s0:n2, b5+20:b5+23], axis=1)
    print(f'{k:2d} g{int(T["goal_id"][k])} MODEL d {m["dmean"]:.3f} v {m["vmean"]:.2f}/{m["vmax"]:.2f} a-std {m["astd"].round(3)} qd-std {m["qdstd"].round(2)} held {m["held"]:.1f}\n'
          f'      REC   d {d_rec.mean():.3f} v {v_rec.mean():.2f}/{v_rec.max():.2f} a-std {T["actions"][k, s0:n2, :6].std(0).round(3)} qd-std {T["obs"][k, s0:n2, b5+7:b5+13].std(0).round(2)}')
```