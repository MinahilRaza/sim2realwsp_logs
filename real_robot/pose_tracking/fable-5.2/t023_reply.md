HYPOTHESIS: Two causes: (1) the robot's 0.2 s look-ahead sent at 10 Hz turns the policy's fast velocity-feedback dither into real arm motion and a limit cycle around the goal; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the pose the policy commands, which never happens with the body frozen.

The replay shows the arm description holds during the recorded runs: with a dead time of 0.02-0.03 s the predicted joint positions match the measured ones to 0.004-0.009 rad rms and the velocities to about 0.09-0.2 rad/s rms, against measured velocity swings of 0.2-0.9 rad/s. The best dead time differs by joint (about 0.02 s for the wrist joints, 0.03-0.04 s for the shoulder and elbow). So the real arm's response to the sent commands is predictable from the logs alone. To test edits I also need the part of the path before the send, which the robot code defines exactly. Next I will reimplement the wrapper's action filter, reference generator and 0.2 s look-ahead in numpy and check that feeding the logged joint targets reproduces the logged reference state and sent commands, and I will measure the within-cycle timing (step durations and when the send happens within a step).

```python
def advance_reference(q, v, goal, requested_speed, max_speed, A, dt):
    cap = np.maximum(np.minimum(requested_speed, max_speed), 0.0)
    one = np.ones_like(q); zero = np.zeros_like(q)
    sign_v = np.sign(v)
    prefix_duration = np.maximum(np.abs(v) - cap, 0.0) / A
    prefix_acc = -sign_v * A
    apq = q + (v*prefix_duration - 0.5*sign_v*A*prefix_duration**2)
    apv = np.where(np.abs(v) > cap, sign_v*cap, v)
    stopping = apq + apv*np.abs(apv)/(2.0*A)
    diff = goal - stopping
    fallback = np.where(apv != 0.0, np.sign(apv), np.where(goal >= apq, one, -one))
    direction = np.where(diff > 0.0, one, np.where(diff < 0.0, -one, fallback))
    distance = direction*(goal - apq); init = direction*apv
    peak = np.sqrt(np.maximum(A*distance + 0.5*init*init, 0.0))
    pos = cap > 0.0
    phase_peak = np.minimum(peak, cap)
    acc_d = np.maximum(np.where(pos, (phase_peak - init)/A, zero), 0.0)
    brk_d = np.maximum(np.where(pos, phase_peak/A, zero), 0.0)
    acc_dist = (cap*cap - init*init)/(2.0*A); brk_dist = cap*cap/(2.0*A)
    safe_cap = np.where(pos, cap, one)
    coast_d = np.maximum(np.where(pos & (peak > cap), (distance - acc_dist - brk_dist)/safe_cap, zero), 0.0)
    def consume(q_, v_, rem, dur, acc):
        used = np.minimum(rem, dur)
        return q_ + v_*used + 0.5*acc*used*used, v_ + acc*used, np.maximum(rem - used, 0.0)
    rem = one*dt
    nq, nv, rem = consume(q, v, rem, prefix_duration, prefix_acc)
    nq, nv, rem = consume(nq, nv, rem, acc_d, direction*A)
    nq, nv, rem = consume(nq, nv, rem, coast_d, zero)
    nq, nv, rem = consume(nq, nv, rem, brk_d, -direction*A)
    finished = dt >= prefix_duration + acc_d + coast_d + brk_d
    return np.where(finished, np.where(pos, goal, apq), nq), np.where(finished, zero, nv)

class RefGen:
    def __init__(self, q0, max_speed=1.2, A=8.0, tau=0.10, b=0.5, dt=0.02, sub=10):
        self.ms, self.A, self.tau, self.b, self.dt, self.sub = max_speed, A, tau, b, dt, sub
        q0 = np.clip(np.array(q0, float), LO, HI)
        self.q = q0.copy(); self.v = np.zeros(6); self.desired = q0.copy(); self.goal = q0.copy()
    def _adv(self, q, v, goal, seconds):
        sdt = self.dt/self.sub
        for _ in range(max(1, int(round(seconds/sdt)))):
            cap = np.minimum(self.ms, np.abs(goal - q)/self.tau)
            q, v = advance_reference(q, v, goal, cap, self.ms, self.A, sdt)
        return q, v
    def step(self, raw_desired):
        self.desired = self.b*self.desired + (1 - self.b)*np.asarray(raw_desired, float)
        self.goal = np.clip(self.desired, LO, HI)
        self.q, self.v = self._adv(self.q, self.v, self.goal, self.dt)
        return self.q.copy()
    def predict(self, seconds):
        return self._adv(self.q.copy(), self.v.copy(), self.goal, seconds)[0]

# open-loop check of the wrapper path against the logs
for k in [1, 6, 15]:
    g = LG[k]; n = len(g['loop_t'])
    rg = RefGen(g['arm_ref_q'][0]); rg.q = g['arm_ref_q'][0].copy(); rg.v = g['arm_ref_v'][0].copy(); rg.desired = g['arm_ref_desired'][0].copy(); rg.goal = g['arm_ref_goal'][0].copy()
    eq = []; es = []; st = g['sent_arm_t']
    for i in range(1, n):
        rg.step(g['policy_arm_des'][i])
        eq.append(np.abs(rg.q - g['arm_ref_q'][i]).max())
        if st[i] != st[i-1]:
            es.append(np.abs(rg.predict(0.2) - g['sent_arm'][i]).max())
    print(f'rollout {k}: max |ref_q model - log| {max(eq):.2e}   max |predict(0.2) - sent| {max(es):.2e}  (n sends {len(es)})')

# within-cycle timing
dts = [[] for _ in range(5)]; off = []
for k in range(20):
    g = LG[k]; st = g['sent_arm_t']; lt = g['loop_t']
    send = np.r_[False, np.diff(st) != 0]
    idx = np.where(send)[0]
    for i in idx:
        off.append(st[i] - lt[i])
        for c in range(5):
            if i + c + 1 < len(lt): dts[c].append(lt[i+c+1] - lt[i+c])
print('send time minus loop_t (ms): median %.1f  p10 %.1f p90 %.1f' % (np.median(off)*1e3, np.percentile(off, 10)*1e3, np.percentile(off, 90)*1e3))
print('step duration (ms) by position after a send step: median', [round(float(np.median(x))*1e3, 1) for x in dts], ' mean', [round(float(np.mean(x))*1e3, 1) for x in dts])
```