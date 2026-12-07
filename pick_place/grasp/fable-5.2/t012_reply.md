HYPOTHESIS: The target gripper's command integrator is about 3.3x slower (my estimate: speed 0.06 instead of 0.2 per step), so grip and release arrive about 10–16 steps late relative to the arm's unchanged schedule; the policy fails where it does not pre-close during the approach (mainly cartons far from the robot, x > 0.15) and where the late release carries the carton past the compartment.

Pre-closing in training depends strongly on carton x: it happens in 100% of near cartons, 88% of middle ones and only 15% of far ones (x > 0.146), and the opening at the firm close correlates +0.62 with x. So the target grasp failures should concentrate on far cartons, where the fingers start from 80 mm. This gives a concrete requirement for the grasp side: the gripper read-out must start narrowing the fingers during the approach for all carton positions, early enough for a gripper that moves 2.4 mm per step. To design and test that offline I need a quantitative finger model, so I will now fit the integrator model (command += s·sign(a7), clipped to ±1; finger target = 0.02·(1 − command) m per finger; fingers track the target unless blocked) to both environments, checking it against free-motion segments and against the observed release lags. This is a model of the data only; if it reproduces the recorded finger traces in both environments with s ≈ 0.2 and s ≈ 0.06, I can use it to predict finger opening under edited gripper commands.

```python
def sim_integrator(a7, s, ca0=0.0):
    """Remembered robosuite gripper mechanism (assumption, checked here): ca += s*sign(a7), clipped to [-1,1];
    returns the per-finger position target p* = 0.02*(1 - ca) AFTER each action (index t -> target valid for obs t+1)."""
    ca = ca0; out = np.zeros(len(a7))
    for t, a in enumerate(a7):
        ca = np.clip(ca + s * np.sign(a), -1, 1)
        out[t] = 0.02 * (1 - ca)
    return out

def model_error(O, A, s, tau):
    """first-order tracking of the target with time constant tau (steps), only scored where fingers are free
    (target more open than the finger, or finger moving freely): we score opening phases at the episode start (t<25)."""
    errs = []
    for e in range(O.shape[0]):
        pstar = sim_integrator(A[e, :, 7], s)
        p = O[e, 0, 60]
        for t in range(0, 25):
            p = p + (pstar[t] - p) * (1 - np.exp(-1 / tau))
            errs.append(p - O[e, t + 1, 60])
    return np.sqrt(np.mean(np.square(errs)))

print('Episode start (free opening), RMS error (mm) of finger position for integrator speed s and tracking lag tau:')
for nm, O, A in [('train', O_tr, A_tr), ('target', O_tg, A_tg)]:
    best = None
    for s in [0.04, 0.05, 0.055, 0.06, 0.065, 0.07, 0.08, 0.1, 0.15, 0.2, 0.25]:
        for tau in [0.5, 1.0, 1.5, 2.0, 3.0]:
            r = model_error(O, A, s, tau) * 1000
            if best is None or r < best[0]: best = (r, s, tau)
    print(f'  {nm}: best RMS {best[0]:.3f} mm at s={best[1]}, tau={best[2]} steps;   s=0.2,tau=1.5: {model_error(O, A, 0.2, 1.5)*1000:.3f} mm;  s=0.06,tau=2: {model_error(O, A, 0.06, 2.0)*1000:.3f} mm')

# release lag check: with the fitted s, when does the target p* pass the held finger position after the open command?
def release_pred(O, A, e, s):
    pstar = sim_integrator(A[e, :, 7], s)
    return pstar
print('\nRelease check (episodes with a lift): open-cmd step, held half-width (mm), step where p* exceeds held half-width, observed step where opening grew 3 mm')
for nm, O, A, to, trel, sel, s in [('train', O_tr, A_tr, to_tr, trel_tr, np.where(ok_tr)[0][:8], 0.2), ('target', O_tg, A_tg, to_tg, trel_tg, np.where(gl)[0], 0.06)]:
    for e in sel:
        pstar = sim_integrator(A[e, :, 7], s)
        held = (finger_width(O[e, to[e]]) / 2)
        k = np.where(pstar[to[e]:] > held)[0]
        print(f'  {nm} ep {e:2d}: open cmd {to[e]:3d}, held {held*1000:5.1f}, p* passes at {to[e] + (k[0] if len(k) else -1):3d}, observed opening +3mm at {trel[e]:3d}')
```