HYPOTHESIS: The target gripper's integrated command runs about 2.5x slower, which causes two failures. On closing, contact comes late and the finger-speed brake on carry onset releases too early, so the carton tips. On opening, there is a 10–17-step dead time while the arm sweeps about -0.1 m in x. When the policy's open decision also comes late (seeds 4 and 17, with the carton carried high at z≈1.0), the carton lands past the -x edge.

Run 83 showed that the a7 pre-activation (z7) does not fall monotonically toward the open command. It dips close to zero at carry onset (training median 0.2), rises to about 2.9, then falls to zero. The release-driving units 150, 132 and 121 take their "open" values at carry onset as well. A uniform bias shift, or a gain on those units, would therefore open mid-carry, which agrees with what run 52 found.

In seeds 4 and 17, z7 lingered between +0.5 and +1.7 while the carton crossed the compartment. A shift of about -1.5 to -2 would have opened them at about (0.03, 0.09), where training opens. So a context-gated lead on a7 is the right shape of fix.

There is also a useful property for testing. An edit that touches only the a7 output row leaves every arm action unchanged, and the gripper command is hidden until the fingers move. So the recorded trajectory stays exactly valid up to the new release step. I can predict release positions offline from an integrator model of the gripper.

This run fits that model to the data: the command integrates sign(a7) at rate s per step, and the fingers open once the command drops below a level u_c. I fit s and u_c per environment from recorded opening steps. The physical claim holds if the target s is about 2–3x smaller than the training s, and if the model reproduces the observed release delays to within about 2 steps.

```python
def finger_open_step(o, t0):
    g = gap(o); hold = g[t0]
    k = np.where(g[t0:] > hold + 0.002)[0]
    return t0 + k[0] if len(k) else -1
def sim_u(a7, s):
    u = np.empty(len(a7)+1); u[0] = -1.0
    for t in range(len(a7)): u[t+1] = np.clip(u[t] + s*np.sign(a7[t]), -1, 1)
    return u   # u[t] = command level before step t's action is applied... u[t+1] after
def pred_open(a7, t0, s, uc):
    u = sim_u(a7, s)
    k = np.where(u[t0+1:] < uc)[0]
    return t0 + k[0] if len(k) else -1
def collect(d, eps):
    out=[]
    for e in eps:
        o,a,ph = d['obs'][e], d['actions'][e], d['phases'][e]
        t0 = open_cmd(o,a,ph)
        if t0 < 0: continue
        tf = finger_open_step(o, t0)
        if tf > 0: out.append((e, t0, tf, a[:,7], o[t0,9]))
    return out
Ctr = collect(tr, range(100)); Ctg = collect(tg, range(20))
for name, C in [('TRAIN',Ctr),('TARGET',Ctg)]:
    best=None
    for s in np.arange(0.02, 0.50, 0.005):
        for uc in np.arange(-0.6, 0.61, 0.05):
            err = np.array([pred_open(c[3], c[1], s, uc) - c[2] for c in C])
            if np.any(err == -1 - np.array([c[2] for c in C])): continue
            m = np.mean(np.abs(err))
            if best is None or m < best[0]: best = (m, s, uc, err)
    m,s,uc,err = best
    print(f"{name}: n={len(C)} best s={s:.3f}/step uc={uc:+.2f} mean|err|={m:.2f} steps, err pctl {np.percentile(err,[10,50,90])}")
    print("   observed delays (fingers move - open cmd):", sorted([c[2]-c[1] for c in C])[:40])
    print("   carton z at open cmd: median %.3f  [%.3f %.3f]" % (np.median([c[4] for c in C]), *np.percentile([c[4] for c in C],[10,90])))
```