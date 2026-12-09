HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the pose the policy commands, which never happens with the body frozen.

The step test is matched well by a dead time of about 0.02 s followed by a cubic move with zero end velocity over the commanded duration (rms error 0.017-0.019 of the step for both durations); a linear ramp or a longer dead time fits worse. That describes a single command from rest. The recorded runs replace the command every 0.108 s while the joint is still moving, so I need to check the same description holds there. Next I will replay the logged sent commands of all 20 target rollouts through this model (each new command, after a dead time, starts a new cubic from the current position and velocity to the sent target over 0.2 s) and compare the predicted joint positions and velocities with the measured ones for several dead times. A small error across all joints and rollouts would give me a data-fitted arm response to use for testing edits; a large error would mean the real arm blends commands differently.

```python
def hermite(q0, v0, q1, D, tau):
    """Cubic from (q0, v0) to (q1, 0) over duration D, evaluated at time tau since start; holds q1 afterwards."""
    u = np.clip(tau/D, 0.0, 1.0)
    h00 = 2*u**3 - 3*u**2 + 1; h10 = u**3 - 2*u**2 + u; h01 = -2*u**3 + 3*u**2
    q = h00*q0 + h10*D*v0 + h01*q1
    dh00 = (6*u**2 - 6*u)/D; dh10 = (3*u**2 - 4*u + 1); dh01 = (-6*u**2 + 6*u)/D
    v = dh00*q0 + dh10*v0 + dh01*q1
    v = np.where(tau >= D, 0.0, v)
    return q, v

class ArmModel:
    """Data model of the real arm: each sent command becomes active after a dead time and starts a cubic from the current state."""
    def __init__(self, q0, v0, target0, dead=0.02, D=0.2):
        self.dead = dead; self.D = D
        self.seg = dict(t0=0.0, q0=np.array(q0, float), v0=np.array(v0, float), q1=np.array(target0, float), D=D)
        self.pending = []           # (activation time, target, duration)
    def send(self, t, target, D=None):
        self.pending.append((t + self.dead, np.array(target, float), self.D if D is None else D))
    def state(self, t):
        while self.pending and self.pending[0][0] <= t:
            ta, tgt, D = self.pending.pop(0)
            q, v = hermite(self.seg['q0'], self.seg['v0'], self.seg['q1'], self.seg['D'], ta - self.seg['t0'])
            self.seg = dict(t0=ta, q0=q, v0=v, q1=tgt, D=D)
        return hermite(self.seg['q0'], self.seg['v0'], self.seg['q1'], self.seg['D'], t - self.seg['t0'])

def replay(g, dead, meas_lat=0.0):
    n = len(g['loop_t']); t0 = g['loop_t'][0]
    lt = g['loop_t'] - t0; st = g['sent_arm_t'] - t0
    arm = ArmModel(g['arm_q'][0, :6], g['arm_qd'][0, :6], g['sent_arm'][0], dead=dead)
    arm.seg['t0'] = min(st[0] + dead, 0.0) if np.isfinite(st[0]) else 0.0
    arm.seg['t0'] = 0.0
    qp = np.zeros((n, 6)); vp = np.zeros((n, 6)); last = st[0]
    for i in range(n):
        qp[i], vp[i] = arm.state(lt[i] - meas_lat)
        if st[i] != last and np.isfinite(st[i]):       # command sent during this step (after the state read)
            arm.send(st[i], g['sent_arm'][i]); last = st[i]
    return qp, vp

print('Replay of logged sent commands through the arm model: rms error over all 20 rollouts, per joint')
for dead in [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]:
    eq = []; ev = []; sq = []; sv = []
    for k in range(20):
        g = LG[k]; qp, vp = replay(g, dead)
        eq.append((qp - g['arm_q'][:, :6])[10:]); ev.append((vp - g['arm_qd'][:, :6])[10:])
    eq = np.concatenate(eq); ev = np.concatenate(ev)
    print(f'dead {dead:.2f}: q rms (rad) {np.sqrt((eq**2).mean(0)).round(4)}  qd rms (rad/s) {np.sqrt((ev**2).mean(0)).round(3)}')
allv = np.concatenate([g['arm_qd'][10:, :6] for g in LG])
print('for scale: measured qd rms per joint', np.sqrt((allv**2).mean(0)).round(3))
```