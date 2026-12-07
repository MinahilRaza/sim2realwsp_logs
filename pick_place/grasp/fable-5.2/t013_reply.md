HYPOTHESIS: The target gripper's command integrator runs at about 0.06 per step instead of 0.2 (3.3x slower), so closing from fully open and releasing a held carton each take about 10–16 steps longer, while the arm keeps its training schedule; the gripper read-out starts closing and opening too late for this gripper.

The integrator model fits both environments: free finger motion is reproduced with speed s = 0.2 in training (RMS 0.7 mm) and s = 0.06 in target (RMS 0.4 mm), and swapping the speeds gives errors of 7 mm. The same model predicts the release: the finger target passes the held half-width 4–6 steps after the open command in training and 15–19 steps after it in target, matching the observed moment the fingers start to move within 2–4 steps in every episode. So the change is a 3.3x slower gripper command integrator, and the extra delay is about 0.29 steps per mm of opening to travel. I will record these findings in the notes, then map the approach-phase width regulator with counterfactual sweeps: for states along the approach in training (near and far cartons), find the opening at which the gripper output crosses zero, as a function of how far the hand is from the carton. This tells me how much extra closing drive the approach needs and whether the regulator exists at all for far cartons.

```python
notes = """# NOTES (policy repair, slow gripper)

## Diagnosis (runs 1-12)
- Matched episodes (same seed) start identical; first field to diverge is gripper_qpos/qvel at step 1.
- Target gripper is ~3.3x slower: integrator model ca += s*sign(a7), clip [-1,1], finger target p*=0.02*(1-ca) m.
  Fit: s=0.2 train (RMS 0.7mm), s=0.06 target (RMS 0.4mm). Only the SIGN of a7 matters.
  Free finger speed: 1.2 mm/step/finger target vs ~3.7-4 train (opening 2.4 vs ~8 mm/step).
- Release lag (open cmd -> fingers move): train median 7 steps (5.5-8), target 12-23 (median 19). Predicted by model.
- Arm lift/carry is NOT gated on finger state (counterfactual width 80..30mm, vel 0/-0.02/-0.06: a1,a3 stay strongly negative at lift time).
- Failure type 1 (seeds 0,3,9,10,14,18,21,22): arm lifts ~6 steps after firm close; fingers still 20-30mm too wide -> no grasp, carton tipped.
- Failure type 2 (seeds 4,17): open cmd at usual point, release 17-18 steps later, hand travels ~7mm/step -> carton carried past x<-0.095 and dropped out of bin.
- Policy has a pre-close width regulator in the approach (a7 dithers around 0). Pre-closing (opening <75mm at firm close) in 68% of train eps:
  100% for near cartons, 88% mid, 15% far (x>0.146). Target successes = pre-closed cases.
- a7 pre-activation in training: ramps down during carry (median +5 at -30 steps, +2.3 at -12, +0.9 at -4 before open cmd);
  approach hovers -0.8..-0.3 then jumps at firm close.
- Gripper readout is distributed over many h1 'phase' units (top-20 units carry -3.8 of -4.8 release drop). Early-flip units
  (124,59,222,120,225,146,238,241,180) flip 12-30 steps before open cmd; late (150,132,134,6,121,110) in last 0-6 steps.

## Plan
- Edit only gripper readout row (W2[7], b2[7]) so arm behaviour per state is unchanged: more closing drive in approach (pre-close for all cartons),
  earlier open during carry (~12 steps). Compare with alternatives (bias only, input rescale of gripper_qvel, arm slow-down).
"""
open('/work/notes.md', 'w').write(notes)

# Counterfactual sweep of the approach regulator: opening at which a7 pre-activation crosses zero (finger velocity set to 0)
wgrid = np.linspace(0.030, 0.082, 27)
def w_des(o, vel=0.0):
    obs = np.repeat(o[None], len(wgrid), 0).copy()
    obs[:, 60] = wgrid / 2; obs[:, 61] = -wgrid / 2; obs[:, 62] = vel; obs[:, 63] = -vel
    z = policy_forward(W, obs)[5][:, 7]
    # a7 increases with width in the regulator; return crossing (nan if no crossing), plus a7 at 80mm and slope
    s = np.sign(z); cr = np.where(s[1:] != s[:-1])[0]
    wd = np.nan
    if len(cr):
        k = cr[-1]; wd = wgrid[k] + (wgrid[k + 1] - wgrid[k]) * (0 - z[k]) / (z[k + 1] - z[k])
    return wd, z[-2], (z[-2] - z[8]) / (wgrid[-2] - wgrid[8]) / 1000   # a7 at 80mm, slope per mm between 46 and 80mm

far = df[(df.x > 0.146) & (df.succ)].ep.values[:4]
near = df[(df.x < 0.062) & (df.succ)].ep.values[:4]
for grp, eps in [('FAR cartons', far), ('NEAR cartons', near)]:
    print(f'\n{grp}: per episode, at steps before firm close: relz cm | actual width mm | a7 actual | w_des (zero crossing, mm) | a7 if 80mm & still | slope per mm')
    for e in eps:
        print(f' ep {e} (x={O_tr[e, 0, 7]:.3f}, y={O_tr[e, 0, 8]:.3f}, firm close {tc_tr[e]})')
        for k in [-40, -30, -24, -18, -12, -8, -4, -2, 0, 2]:
            t = tc_tr[e] + k
            if t < 5: continue
            o = O_tr[e, t]; wd, z80, sl = w_des(o)
            print(f'   k={k:+3d} relz {o[2]*100:5.1f} | {finger_width(o)*1000:5.1f} | {Z_tr[e, t, 7]:+5.2f} | {wd*1000:6.1f} | {z80:+5.2f} | {sl:+.3f}')
```