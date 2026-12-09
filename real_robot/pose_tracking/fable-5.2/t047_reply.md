HYPOTHESIS: Two causes: (1) the policy's fast frame-to-frame velocity feedback has a loop gain well above 1 once the robot's 0.2 s look-ahead at 10 Hz passes fast action changes to the arm, producing the limit cycle; (2) the arm pathway reads the measured body pitch and roll and holds the fingertip 0.03-0.07 m off the goal until the body reaches the commanded pose, which never happens with the body frozen.

Measured on the fast band only, the edit with averaging at half strength cuts the action swing on the recorded oscillation by a median factor of 5.6 and 5.7 on a4 and a5 and 3.4 on a2 and a3 (minima 2.5-3.3), which now meets the criterion I set. Weakening the velocity pathway further does not raise this (5.5-6.0 and 3.4-3.8 at 0.25, 0.1 and 0), so half strength is already at the plateau, while plain scaling to 0.25 reaches only about 2.9; the body routing alone changes nothing in the fast band. With the robot's look-ahead passing roughly twice as much at small amplitude, that puts the loop gain at the old oscillation frequency near 0.35-0.4, in line with the margin of about 3 from the oscillation-prone model. On training hold data the wrist roll dither also drops, from 0.023 to 0.008. So I keep averaging at half strength plus routing at 0.8. Before saving I will run three more breadth tests in the robot-side loop: the four target goals as one chain from the (0.8, 0, 0.4) start, 100 goals shifted by up to 5 cm from the training goals, and a body that is slightly off nominal (pitch or roll of 0.03 rad, height 0.50 m).

```python
t0 = time.time()
def fp_for_goal(Wd, goal_xyz, q_init, a_init):
    tb = np.array([goal_xyz[0], goal_xyz[1], goal_xyz[2] - 0.52])
    q, a, e, res = fixed_point(Wd, tb, q_init, a_init, f1x=F1X_T, base=BASE_T); return tb, q, a, np.linalg.norm(e)

def run_chain(Wd, play=(0,)*6, noise=None, label=''):
    goals = [(1.25, 0, 0.85), (1.0, 0.2, 0.55), (0.8, -0.2, 0.75), (0.6, -0.5, 0.55)]
    tb, q, a, e0 = fp_for_goal(Wd, (0.8, 0, 0.4), HOLD[10]['q'], HOLD[10]['a'])       # start: hold pose for (0.8, 0, 0.4)
    ah = np.tile(a, 10); out = []
    for g in goals:
        tb = np.array([g[0], g[1], g[2] - 0.519])
        r = sim_target_batch(Wd, tb[None], q[None], ah[None], play=play, noise=noise, rec_actions=True)
        out.append(f'{"OK" if r["ok"][0] else "--"} d {r["dfin"][0]:.3f} v {r["vmax"][0]:.2f}{"H" if r["latched"][0] else " "}')
        q = r['q'][0]; ah = r['a'][-10:, 0, :].astype(float).ravel()
    print(f'  chain {label:22s}: ' + ' | '.join(out))
print('Four target goals as one chain from the (0.8, 0, 0.4) hold pose, robot-side loop, last 1 s of each 8 s')
for name, Wv in [('original', Wn), ('F2 edited', WF2)]:
    run_chain(Wv, label=name + ' ideal'); run_chain(Wv, play=(0, 0.012, 0, 0, 0, 0), label=name + ' play')
run_chain(WF2, noise=(0.005, 0.05), label='F2 edited noise')

rng = np.random.default_rng(7); shift = rng.uniform(-0.05, 0.05, (100, 3)); TGT_new = TGT_tr + shift
for name, Wv in [('original', Wn), ('F2 edited', WF2)]:
    r = sim_target_batch(Wv, TGT_new, Q0_tr, AH0_tr); report(f'shifted goals, {name}', r)
print('Body slightly off nominal (edited policy, 100 goals):')
for lab, base in [('pitch +0.03', np.array([0, 0, 0, 0, 0, 0, 0.03, 0, -1.0, 0.03, 0, 0.519])), ('pitch -0.03', np.array([0, 0, 0, 0, 0, 0, -0.03, 0, -1.0, -0.03, 0, 0.519])),
                  ('roll +0.03', np.array([0, 0, 0, 0, 0, 0, 0, -0.03, -1.0, 0, 0.03, 0.519])), ('height 0.50', np.array([0, 0, 0, 0, 0, 0, 0.006, 0.002, -1.0, 0.006, -0.002, 0.50]))]:
    tg = TGT_tr.copy()
    if lab == 'height 0.50': tg[:, 2] += 0.019
    r = sim_target_batch(WF2, tg, Q0_tr, AH0_tr, base=base); report('  ' + lab, r)
print('time %.0f s' % (time.time() - t0))
```