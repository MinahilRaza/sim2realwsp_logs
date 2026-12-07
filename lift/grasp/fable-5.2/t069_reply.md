HYPOTHESIS: the cube is about three times heavier in the target environment; its larger table friction slows the finger that pushes it, so it is clamped off-centre and the policy reads that as a sideways reach error and presses the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold, and tipped cubes freeze the policy on an out-of-range tilt reading.

The saved weights are verified. They equal the in-memory candidate, and only the intended entries changed (first-layer columns 3, 4, 56 and 57, the first-layer bias, three entries of W2 in column 125 and three biases). They reproduce the predictions:

- **Stall:** drive +0.052 to +0.221, settling at 47.5 mm with the heavy cube.
- **Jams:** -0.067 to +0.261 and -0.145 to -0.015.
- **Frozen states:** 0.000 to +0.092.
- **Normal holds:** +0.044 extra drive (about +2 mm).
- **Pre-contact:** mean action change 0.0004 (max 0.026).

A copy is in /work/best_1. The notes did not get written because the text variable was lost with the earlier failed run, so I write them now.

I also want strength evidence for each component rather than only the on/off comparison. I will sweep the finger-midpoint weight (0, 0.25, 0.5, 0.75), the tilt scale (1, 0.5, 0.25, 0) and the feed-forward multiple (0, 1, 2), one at a time around the saved setting, and report the drives in the stall, jam, frozen and hold groups, the stall settling height and the hold shifts. I expect monotonic effects, with the geometric value 0.5 for the midpoint being where the stall and jam readings are neutralised without over-correction.

```python
notes_add = r"""

## Mechanisms found (runs 47-65)
- Equilibrium model (kinematics fitted from data; 'same grasp at shifted height' counterfactual states; vertical drive = Jz . a_arm):
  holds sit where drive = load level: 0.020 (train cube), 0.058 (target cube). Hold loop slope ~0.02 drive per mm.
  Train-cube load vs extra target load per joint -> mass ratio ~3x (2.9, 3.3, 2.4 on j1, j3, j5).
- Drops happen with gripper command saturated closed (c=+1): NOT a grip-command problem. They are corner pinches on diagonal cubes
  (yaw 35-45 deg): 5 of 6 such target episodes are the troubled ones (0, 8, 15, 16, 18). Not addressed by any edit.
- STALL/JAM MECHANISM: finger lands on a cube that is 12-16 mm off in y; heavy cube is not pushed to the centre -> clamped ~+10 mm off-centre
  (fingers 15/34 mm in ep6, 15-17/40 in jams = one finger sitting on top of the cube). Policy reads g2c_y=+10 mm as a sideways reach error;
  the joint-1 part of that reflex (+0.024 a1 per mm; masked by saturation in approach) presses the hand down.
  Setting g2c_y -> 0 raises vertical drive by +0.13 (ep6 stall), +0.17 (ep16 jam), +0.10 (ep18 jam).
  In closed hand: g2c_y + (finger1+finger2)/2 = 0 +- 2 mm; finger midpoint = 0 (0.02 mm) in approach. Finger axis = world y (0.992-1.0).
- Frozen states: tilt-removed policy on tipped cube == original policy on equivalent upright cube (|d arm a| 0.01-0.08).
- Unit 125 (layer 1): +0.99 gripper closed & lifting (also closed on nothing), -0.999 approach, +0.4 in stall; own W2 weight on a1 = -0.132.
- Hold droop: target gripper ends 3.9 mm lower, cube 5.3 mm lower than train on average (train rises 2.4 mm during hold, target falls 1.0).
- y offset at descent = 0.23*initial offset + 5.5 mm (stiff loop, deliberate fixed point); alignment edit judged too risky (not done).

## Edits
- F1 (rejected): rank-1 projection on W2 row 1 removing readout of mean g2c_y direction: only ~60% effect in stall/jam
  (drive +0.095 / -0.015 / -0.108), perturbs a1 by 0.08 in holds.
- G1: W0[:,56], W0[:,57] += 0.5 * W0[:,8] * sd_k/sd_8, b0 += 0.5*W0[:,8]*(mu56+mu57)/sd8 -> units read g2c_y + finger midpoint.
  Alone: stall drive 0.052 -> 0.183, jam16 -0.067 -> +0.129, jam18 -0.145 -> -0.048; approach unchanged.
- E1: W0[:,3:5] = 0, b0 keeps the constant for an upright cube (reads tilt = 0).
- F2: a1 -0.050, a3 +0.026, a5 +0.023 through unit 125: W2[i,125] += c/2, b2[i] += c/2. (+0.037 drive in holds = +2 mm.) F2 alone: stall settles 37.7 mm (fail).
- SAVED (run 66, verified run 68) = G1 + E1 + F2 in /work/edited, copy in /work/best_1. build(W) in kernel reproduces it.
  Verified: stall settles 47.5 mm; jam16 drive +0.261; jam18 -0.015; frozen +0.092; target hold drive +0.103 (+2.3 mm); train hold +1.0 mm;
  pre-contact mean action change 0.0004.
- NOTE: in run 48 the name `load` was overwritten by a float; restored as a function in run 68. Use LOAD_TR / LOAD_TG for load levels.
"""
open('/work/notes.md', 'a').write(notes_add)

def metrics(Wx):
    out = {}
    for gn in ('train hold', 'target hold', 'ep6 stall', 'ep16 jam', 'ep18 jam', 'frozen (8 eps)', 'approach t=30-75', 'closing/lift t=85-104'):
        v, a = drive_and_grip(Wx, classes[gn]); out[gn] = v.mean()
    cs = curve(Wx, Go[6, 130:430]); out['stall settles (mm)'] = (Go[6, 130:430, 2].mean() - 0.8) * 1000 + stable_eq(cs, LOAD_TG)
    a_b = policy_act(W, classes['train hold']); out['train hold |d arm|'] = np.abs(policy_act(Wx, classes['train hold'])[:, :7] - a_b[:, :7]).mean()
    return out
sweeps = [('saved (alpha .5, tilt 0, m 1)', dict())] + [(f'alpha={a}', dict(alpha=a)) for a in (0.0, 0.25, 0.75)] + [(f'tilt scale={s}', dict(tilt_scale=s)) for s in (1.0, 0.5, 0.25)] + [(f'feed-forward x{m}', dict(m=m)) for m in (0.0, 2.0)]
res = {nm: metrics(build(W, **kw)) for nm, kw in sweeps}
res['original'] = metrics(W)
dfm = pd.DataFrame(res).T
print(dfm.round(3).to_string())
```