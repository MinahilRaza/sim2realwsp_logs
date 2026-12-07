HYPOTHESIS: The target gripper actuates about 3.1x slower (integrator step 0.059 instead of 0.183, plus about 2 steps of actuator lag); the policy starts and paces its finger closing for the fast gripper, so at the arm reversal the fingers are still well above carton width and the lifting hand tips the carton, and the release takes about 20 steps instead of 7, so the hand carries the carton 3-7 cm further toward the far edge of the compartment before it drops.

No approach unit switches at a consistent 15-20 steps before the reversal: most switch in the last 5-9 steps (when the fingers start to move), and the few that switch earlier (39, 34, 62, 11) do so 34-48 steps before for far cartons and only 4-6 steps before for near ones, so they track reach distance, not approach progress. A late-approach trigger is therefore not available from single units, and a phase-wide offset stays the practical carrier. What I can still shape is how the offset depends on the finger opening: a larger offset while the fingers are wide open that fades as they close would pre-position everyone at about 60 mm early and then leave the policy's own schedule to finish, which should cut both the late tail and the very early closers. I will test that idea in the idealised replay first (offset minus a term proportional to the closure), against the plain offsets, before deciding whether it is worth building from the network's width signal. The comparison is the share of states within 5 and 10 mm at the reversal against the share reaching 60 mm more than 12 steps early.

```python
def replay_hook_w(dd, eps, T, fn, s=S_TG, beta=B_TG, gamma=G_TG):
    n = len(eps); obs = dd['obs'][eps]
    w = dd['width'][eps, 0].copy(); ca = 1 - w/40.0; v = np.zeros(n)
    Wout = np.zeros((n, T+1)); Wout[:, 0] = w
    for t in range(T):
        o = obs[:, t].copy(); o[:, 60] = w/2000.0; o[:, 61] = -w/2000.0; o[:, 62] = kv*v/2000.0; o[:, 63] = -kv*v/2000.0
        a7 = fn(pre_out(W, o)[:, 7], w, t)
        ca = np.clip(ca + s*np.sign(a7), -1, 1)
        v = beta*v + gamma*(40*(1 - ca) - w); wn = w + v
        hi = wn > 80.0; wn[hi] = 80.0; v[hi] = 0
        lo = (wn < gw_v) & (t >= trev_v - 18); v[lo] = (gw_v - w)[lo]; wn[lo] = gw_v[lo]
        w = np.maximum(wn, 0.0); Wout[:, t+1] = w
    return Wout
before_rev = lambda t: (t < trev_v - 1)          # offsets act only before the arm reversal (as the phase units would deliver them)
cands = [('plain offset +0.6', lambda a, w, t: a + 0.6*before_rev(t)),
         ('plain offset +0.8', lambda a, w, t: a + 0.8*before_rev(t)),
         ('offset 1.2 - 0.06/mm of closure', lambda a, w, t: a + (1.2 - 0.06*(80 - w))*before_rev(t)),
         ('offset 1.0 - 0.04/mm of closure', lambda a, w, t: a + (1.0 - 0.04*(80 - w))*before_rev(t)),
         ('offset 1.5 - 0.075/mm of closure', lambda a, w, t: a + (1.5 - 0.075*(80 - w))*before_rev(t)),
         ('offset 1.2 - 0.06/mm, floor +0.3', lambda a, w, t: a + np.maximum(1.2 - 0.06*(80 - w), 0.3)*before_rev(t)),
         ('offset 1.4 - 0.05/mm, floor +0.4', lambda a, w, t: a + np.maximum(1.4 - 0.05*(80 - w), 0.4)*before_rev(t))]
for label, fn in cands:
    _ = summarize(replay_hook_w(D['tr'], eps_v, TMAX, fn), 'slow gripper, ' + label)
```