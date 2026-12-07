HYPOTHESIS: The 2-step action delay alone destabilises the policy's lateral and wrist position loops (joints 0, 2, 4, 5, 6) into a slow oscillation with a period of about 11 steps (the softer kp-25 controller by itself is harmless and even calming); the gripper command rides on that oscillation and crosses zero early, so the fingers close 1 to 2 cm too high and the cube is pinched near its top, slips, or hangs below the success height.

The linearised loop model reproduces what was recorded, which validates it as an analysis tool. With the training response (kp 50, no delay) the dominant mode at descent states has period 2.0, matching the step-to-step chatter seen in training; with the target response (kp 25, delay 2) 85 to 91 percent of states have a growing mode with median period 11 to 12 steps, matching the measured 10 to 14. Separating the two changes is informative: kp 25 with no delay gives no unstable state at all, kp 25 with delay 1 gives 7 percent, and kp 50 with delay 2 is worse than the target (radius 1.16). So the delay is the cause, and scaling the arm outputs up to make up for the softer controller would deepen the instability; I am ruling that fix out on this evidence. I will now build the first candidate, a velocity-driven lead in the first layer: every position-like input (joint angles and their cos and sin, end-effector position and orientation, gripper-to-cube vector) is read as its value extrapolated by velocity times a horizon tau, implemented by adding to the joint-velocity columns of W0 the corresponding combination of position columns, with the matching bias term. The physically motivated horizon is the delay, 0.1 s. I will scan tau to see that the predicted stability changes smoothly and that 0.1 s is not on an edge, and compare against the alternative of reducing the output gain of the oscillating joints. The check that should pass: the fraction of descent states with a growing slow mode under the target response drops from about 0.9 towards zero.

```python
import numpy as np
sig = np.sqrt(NORM['obs_var'] + NORM['epsilon']); mu = NORM['obs_mean']
near = (oall[:, :, 47] < 0.93)
q0 = oall[:, :, 10:17][near].mean(0)
print('nominal joint configuration near the table q0:', q0.round(3), ' sd:', oall[:, :, 10:17][near].std(0).round(3))

def lead_matrix(use_g2c=True, use_quat=True, use_cube=False):
    # d(obs)/d(q) at the nominal configuration: [60,7]
    G = np.zeros((60, 7))
    G[10:17] = np.eye(7); G[17:24] = np.diag(-np.sin(q0)); G[24:31] = np.diag(np.cos(q0))
    G[45:48] = Jk[:3]
    if use_quat: G[48:52] = Jk[3:7]; G[52:56] = Jk[7:11]
    if use_g2c: G[7:10] = -Jk[:3]
    if use_cube: G[0:3] = Jk[:3]
    return G

def make_lead(Wbase, tau, joints=range(7), **kw):
    # read position-like inputs as  o + tau * G @ v  (v = joint velocity):  fold into W0 velocity columns and b0
    G = lead_matrix(**kw)
    Wn = {k: v.copy() for k, v in Wbase.items()}
    W0s = Wbase['W0'] / sig[None, :]                      # weights per raw-unit input
    for j in joints:
        col = W0s @ (tau * G[:, j])                        # effect of 1 rad/s of joint j velocity, per hidden unit
        Wn['W0'][:, 31 + j] = Wbase['W0'][:, 31 + j] + col * sig[31 + j]
        Wn['b0'] = Wn['b0'] + col * mu[31 + j]
    return Wn

def scale_outputs(Wbase, g, joints):
    Wn = {k: v.copy() for k, v in Wbase.items()}
    for j in joints:
        Wn['W2'][j] = Wbase['W2'][j] * g; Wn['b2'][j] = Wbase['b2'][j] * g
    return Wn

# equivalence check of the lead edit: edited policy on obs == original policy on extrapolated obs
tau = 0.1; G0 = lead_matrix()
ob = otg[:, 60:140].reshape(-1, 60)
ob_ex = ob + tau * ob[:, 31:38] @ G0.T
print('lead edit equals original policy on extrapolated observations: max abs diff %.2e' % np.abs(policy_act(make_lead(W, tau), ob) - policy_act(W, ob_ex)).max())

def loop_summary2(Wd, o, a, eps, P, E, d, offsets=(-30, -24, -18, -12, -6)):
    rho, per = [], []
    for e in eps:
        tt = first_sustained_close(a, e)
        if tt is None or tt < 60: continue
        for off in offsets:
            ob = o[e, tt + off]
            r, p, ev = closed_loop(policy_gain(Wd, ob), ob, P, E, d)
            rho.append(r); per.append(p)
    rho, per = np.array(rho), np.array(per)
    fin = np.isfinite(per) & (rho > 1.001)
    return np.median(rho), np.percentile(rho, 90), (rho > 1.001).mean(), (np.median(per[fin]) if fin.any() else np.nan)

print('\nCandidate A: velocity lead, horizon tau.  Columns: median radius, 90th pct, fraction unstable, median period of unstable mode')
print('%-10s | %-34s | %-34s | %-34s' % ('tau (s)', 'target states / target plant', 'train states / target plant', 'train states / train plant'))
for tau in [0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2]:
    Wd = make_lead(W, tau)
    r1 = loop_summary2(Wd, otg, atg, range(20), P_tg, E_tg, 2)
    r2 = loop_summary2(Wd, otr, atr, range(20), P_tg, E_tg, 2)
    r3 = loop_summary2(Wd, otr, atr, range(20), P_tr, E_tr, 0)
    print('%-10.3f | %.3f %.3f %.2f %5.1f           | %.3f %.3f %.2f %5.1f           | %.3f %.3f %.2f %5.1f' % ((tau,) + r1 + r2 + r3))

print('\nCandidate B: output gain g on the oscillating joints 0,2,4,5,6 (no lead)')
for g in [1.0, 0.7, 0.5, 0.35, 0.25]:
    Wd = scale_outputs(W, g, [0, 2, 4, 5, 6])
    r1 = loop_summary2(Wd, otg, atg, range(20), P_tg, E_tg, 2)
    r2 = loop_summary2(Wd, otr, atr, range(20), P_tg, E_tg, 2)
    r3 = loop_summary2(Wd, otr, atr, range(20), P_tr, E_tr, 0)
    print('%-10.2f | %.3f %.3f %.2f %5.1f           | %.3f %.3f %.2f %5.1f           | %.3f %.3f %.2f %5.1f' % ((g,) + r1 + r2 + r3))
```