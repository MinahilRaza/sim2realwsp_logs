HYPOTHESIS: The target gripper's integrated command moves about 2.5x slower, which causes two failures. On closing, contact comes late and the finger-speed brake on carry onset releases too early, so the carton tips. On opening, there is a 10–17-step dead time during which the arm keeps moving about -0.1 m in x; cartons opened late, at x≈-0.05 (seeds 4 and 17), therefore land past the compartment's -x edge at -0.095.

Run 82 changed my picture of the release failures. In training, seeds 4 and 17 opened at x≈+0.08, y≈0.08 and released within 5–7 steps. In the target, the same seeds opened much later along the path (x≈-0.05, y≈0.15), and then drifted -0.10 to -0.11 m during the 15–17-step dead time. Target successes 7 and 15 also ended near the edge (x≈-0.04), so even the successes have little margin. The drop in a7's pre-activation before the open command (-3.3 over 15 steps) is spread across many units; the top 5 give only 25%. A clean single-unit release lever is therefore unlikely.

This run tests whether that drop is *specific* to the release context. For the main release-driving units I print the a7 pre-activation and their activations at fixed anchors: around grasp, mid-carry, and 15, 8, 4 and 0 steps before the open command, in both environments. I also look at target seeds 4 and 17 at the moment the carton passes the point where training opened, to see which signal failed to trigger.

If these units sit flat through grasp and carry and only move in the last ~10 steps, a release-pathway gain edit can advance the open command without touching closing. If they also move at grasp, that edit would disturb closing, and I'd rather reduce the arm's drift during the dead time.

```python
REL = [150,132,110,134,121,6,124]
def anchors(d, e):
    o,a,ph = d['obs'][e], d['actions'][e], d['phases'][e]
    t0 = open_cmd(o,a,ph); g = d['phase_first_step'][e][1]; c = d['phase_first_step'][e][3]
    if t0 < 20 or g < 0 or c < 0: return None
    ts = [g, g+8, (c+t0)//2 if t0-c>20 else max(c,t0-20), t0-15, t0-8, t0-4, t0]
    ts = [min(max(t,0),499) for t in ts]
    _,_,_,_,h1,out = policy_forward(W0o, o[ts])
    z7 = h1@W0o['W2'][7] + W0o['b2'][7]
    return z7, h1[:,REL]
lab = ['grasp','grasp+8','midcarry','t0-15','t0-8','t0-4','t0']
for name,d,eps in [('TRAIN',tr,range(100)),('TARGET',tg,range(20))]:
    R=[anchors(d,e) for e in eps]; R=[r for r in R if r is not None]
    Z=np.median([r[0] for r in R],0); H=np.median([r[1] for r in R],0)
    print(name, 'n',len(R),' z7 med:', dict(zip(lab,np.round(Z,2))))
    for j,u in enumerate(REL): print(f'   u{u:3d}', np.round(H[:,j],2))
# target seeds 4,17: when carton passes near the training open point, what are z7 and units?
for s in [4,17]:
    e = tseeds.index(s); o=tg['obs'][e]; a=tg['actions'][e]; ph=tg['phases'][e]
    t0 = open_cmd(o,a,ph); c=tg['phase_first_step'][e][3]
    ts = np.arange(max(c-5,0), t0+1, 3)
    _,_,_,_,h1,_ = policy_forward(W0o,o[ts]); z7=h1@W0o['W2'][7]+W0o['b2'][7]
    print(f'seed {s} carry@{c} open@{t0}')
    for t,z,hh in zip(ts,z7,h1[:,REL]):
        print(f'   t{t} milk ({o[t,7]:+.3f},{o[t,8]:+.3f},{o[t,9]:.3f}) gap {gap(o[t]):.3f} z7 {z:+.2f} units',np.round(hh,2))
```