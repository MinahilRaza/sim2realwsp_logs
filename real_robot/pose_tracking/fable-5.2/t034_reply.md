HYPOTHESIS: Two causes: (1) the policy's velocity feedback (joint target shifts of up to 0.45 rad per rad/s) has a loop gain well above 1 at the oscillation frequency once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

The static comparison over 99 training goals favours routing the body command into the body pose reading. The original policy has a median hold error of 0.034 m with only 9 goals inside the hold gate's 0.02 m radius. With routing strength 0.65 to 1.0 the median drops to 0.011-0.014 m, 98 goals are below 0.05 m, 95-96 below 0.035 m and about 70 below 0.02 m; the four target goals go to about 0.034, 0.016-0.024, 0.009-0.013 and 0.004-0.015 m, and the result is flat across that range of strengths. Scaling the error input is weaker (x3 gives a median of 0.016 m but leaves goal 0 at 0.051 m) and sends one goal to a different hold point 0.9 m away, so it is the riskier option. These are static predictions; the routing also adds an internal feedback path from the body outputs to the inputs, whose dynamic effect is untested. To get numbers for both environments I need a closed-loop model of the training side as well. Next I will build batched closed loops for both: the training path (filter, 2-step delay, 500 Hz reference, joints tracking the reference with a lag fitted to the training data, observation noise) and the robot path, and first check that the original policy in the training model reproduces the recorded outcome (94 of 100 successes, similar final distances).

```python
# ---- joint tracking lag in training: fit q - ref = -tau * ref_qd on training data (model of the data)
num = np.zeros(6); den = np.zeros(6)
for k in range(100):
    n = LR[k]; e = (R['arm_q'][k, :n] - R['reference_q'][k, :n]).astype(float); v = R['reference_qd'][k, :n].astype(float)
    ok = np.isfinite(e).all(1) & np.isfinite(v).all(1); num += -(e[ok]*v[ok]).sum(0); den += (v[ok]**2).sum(0)
TAU_PD = num/den
print('training joint tracking lag tau (s) per joint:', TAU_PD.round(4))

class GateB:
    def __init__(self, N, er=0.02, xr=0.04, ev=1.0, es=20):
        self.er, self.xr, self.ev, self.es = er, xr, ev, es
        self.held = np.zeros(N, bool); self.count = np.zeros(N, int); self.sum = np.zeros((N, 9)); self.act = np.zeros((N, 9))
    def apply(self, actions, dist, vmax):
        was = self.held & (dist <= self.xr); calm = ~was & (dist < self.er) & (vmax < self.ev)
        count = np.where(calm, self.count + 1, 0); a = np.clip(actions, -1, 1)
        s = np.where(calm[:, None], self.sum + a, 0.0); new = calm & (count >= self.es); mean = s/np.maximum(count, 1)[:, None]
        out = np.where(was[:, None], self.act, np.where(new[:, None], mean, actions))
        self.act = np.where(new[:, None], mean, self.act); self.held = was | new
        self.count = np.where(new, 0, count); self.sum = np.where(new[:, None], 0.0, s)
        return out

def ref_advance(q, v, goal, seconds, ms=1.2, A=8.0, tau=0.10, sdt=0.002):
    for _ in range(max(1, int(round(seconds/sdt)))):
        q, v = advance_reference(q, v, goal, np.minimum(ms, np.abs(goal - q)/tau), ms, A, sdt)
    return q, v

def build_obs(base, frames, ah): return np.c_[base, frames.reshape(len(frames), -1), ah.reshape(len(ah), -1)]
def make_frame(qm, qdm, f1x, tgt):
    q7 = np.c_[qm, f1x]; tip, J = fk(q7); tipv = np.einsum('nij,nj->ni', J[:, :, :6], qdm)
    return np.c_[q7 - DEFQ, qdm, np.zeros(len(qm)), tgt, 5.0*(tgt - tip), tipv], np.linalg.norm(tgt - tip, axis=1)

def sim_train_batch(Wd, TGT, Q0, AH0, F1X, steps=400, delay=2, seed=0, noise=True, gate_on=True, tau_pd=TAU_PD):
    rng = np.random.default_rng(seed); N = len(Q0); q = Q0.copy(); qd = np.zeros((N, 6))
    rq = Q0.copy(); rv = np.zeros((N, 6)); ah = AH0.reshape(N, 10, 9).copy()
    desired = np.clip(CENTER + np.clip(ah[:, -1, :6], -1, 1)*HALF, LO, HI); desired = Q0.copy()
    buf = np.tile(desired[:, None, :], (1, delay + 1, 1)); gate = GateB(N); frames = None
    D = np.zeros((steps, N)); S = np.zeros((steps, N)); Hh = np.zeros((steps, N), bool); Aall = np.zeros((steps, N, 9), np.float32)
    k_sub = 1 - np.exp(-0.002/tau_pd)
    for t in range(steps):
        qm = q + (rng.uniform(-0.005, 0.005, (N, 6)) if noise else 0); qdm = qd + (rng.uniform(-0.05, 0.05, (N, 6)) if noise else 0)
        frame, dist_m = make_frame(qm, qdm, F1X, TGT)
        frames = np.tile(frame[:, None, :], (1, 6, 1)) if frames is None else np.concatenate([frames[:, 1:], frame[:, None, :]], 1)
        base = np.tile(np.r_[np.zeros(6), [0, 0, -1.0], [0, 0, 0.52]], (N, 1))
        if noise: base = base + np.c_[rng.normal(0, 0.05, (N, 6)), rng.normal(0, 0.02, (N, 3)), rng.uniform(-0.01, 0.01, (N, 3))]
        raw = np.clip(fwd_batch(Wd, build_obs(base, frames, ah)), -3, 3)
        tip, J = fk(np.c_[q, F1X]); dist = np.linalg.norm(TGT - tip, axis=1); speed = np.linalg.norm(np.einsum('nij,nj->ni', J[:, :, :6], qd), axis=1)
        applied = gate.apply(raw, dist, np.abs(rv).max(1)) if gate_on else raw
        desired = 0.5*desired + 0.5*(CENTER + np.clip(applied[:, :6], -1, 1)*HALF)
        buf = np.concatenate([desired[:, None, :], buf[:, :-1]], 1); goal = np.clip(buf[:, delay], LO, HI)
        q_prev = q.copy()
        for s_ in range(10):
            q = q + k_sub*(rq - q)
            rq, rv = advance_reference(rq, rv, goal, np.minimum(1.2, np.abs(goal - rq)/0.10), 1.2, 8.0, 0.002)
        qd = (q - q_prev)/0.02
        D[t], S[t], Hh[t], Aall[t] = dist, speed, gate.held, raw
        ah = np.concatenate([ah[:, 1:], raw[:, None, :]], 1)
    return dict(dist=D, speed=S, held=Hh, a=Aall, ok=(D[-50:] < 0.05).all(0) & (S[-50:] < 0.20).all(0), q=q)

ks_tr = list(range(100))
TGT_tr = np.array([R['obs'][k, 0, b5+14:b5+17] for k in ks_tr], float); Q0_tr = np.array([R['obs'][k, 0, b5:b5+6] for k in ks_tr], float) + DEFQ[:6]
AH0_tr = np.array([R['obs'][k, 0, 150:240] for k in ks_tr], float); F1_tr = np.array([R['obs'][k, 0, b5+6] for k in ks_tr], float)
import time; t0 = time.time()
tr0 = sim_train_batch(Wn, TGT_tr, Q0_tr, AH0_tr, F1_tr)
rec_ok = R['success'].astype(bool)
d_rec = np.array([np.linalg.norm(R['obs'][k, LR[k]-50:LR[k], b5+17:b5+20], axis=1).mean()/5 for k in ks_tr])
print(f'training model, ORIGINAL policy: success {tr0["ok"].sum()}/100 (recorded {rec_ok.sum()}/100); agreement on per-rollout outcome {(tr0["ok"] == rec_ok).mean():.2f}; time {time.time()-t0:.0f} s')
dm = tr0['dist'][-50:].mean(0); print('final distance model vs recorded: corr %.3f, mean abs diff %.4f m; model p50 %.3f recorded p50 %.3f' % (np.corrcoef(dm, d_rec)[0, 1], np.abs(dm - d_rec).mean(), np.median(dm), np.median(d_rec)))
print('model fails:', np.where(~tr0['ok'])[0], ' recorded fails:', np.where(~rec_ok)[0], ' model latch fraction', tr0['held'][-1].mean(), 'recorded', np.mean(np.nansum(R['hold_held'], 1) > 0))
first_near_m = np.array([np.argmax(tr0['dist'][:, i] < 0.05) if (tr0['dist'][:, i] < 0.05).any() else -1 for i in range(100)])
print('first step with dist<0.05: model median', np.median(first_near_m[first_near_m >= 0]), ' tail speed mean model %.3f' % tr0['speed'][-50:].mean(), ' wr1 action std tail model %.3f' % tr0['a'][-100:, :, 5].std(0).mean())
```