HYPOTHESIS: the cube is about three times heavier in the target environment; its larger table friction slows the finger that pushes it, so it is clamped off-centre and the policy reads that as a sideways reach error and presses the hand down instead of lifting (stall and jams); the weight also loads the arm in every hold (a sag that grows to about 4–5 mm by the end of the episode), and tipped cubes freeze the policy on an out-of-range tilt reading.

The drift comparison puts numbers on the hold effect. Over the hold the training gripper rises 2.4 mm while the target gripper falls 1.0 mm, and the target cube ends 5.3 mm lower on average (58.2 against 63.5 mm). The extra joint drift is mainly on joints 1 and 3 (+15.6 and +19.6 mrad), which moves the hand 4.7 mm outward and 3.4 mm down. That is a weakly regulated direction rather than the load direction itself, so the drift idea is only partly supported. But a feed-forward that cancels the load on each joint removes the push in every direction, so it should bring the hold back toward the training pattern (roughly +4 mm at the end).

I now save the combined edit. The offline check it had to pass, and did in runs 63 and 64, was: stall settling above 45 mm with the heavy cube (47.7 mm); jam and frozen drives raised (to +0.26, -0.01 and +0.09); pre-contact actions unchanged; normal holds moved by about +2 mm. In this run I rebuild the tensors from scratch, with the tilt edit made exactly neutral for an upright cube. I confirm the saved weights reproduce the in-memory candidate and its key numbers, keep a copy, and write the notes.

```python
import shutil, os
W_orig = {k: load_original(k) for k in NAMES if k in ('W0', 'b0', 'W1', 'b1', 'W2', 'b2')}

def build(Wb, alpha=0.5, tilt_scale=0.0, m=1.0, unit=125):
    Wn = {k: v.copy() for k, v in Wb.items()}
    W0o = Wb['W0']
    # E1: cube tilt reading (cube_quat x, y = obs 3, 4) scaled by tilt_scale around the upright value 0
    for k in (3, 4):
        Wn['W0'][:, k] = tilt_scale * W0o[:, k]
        Wn['b0'] = Wn['b0'] + (1 - tilt_scale) * W0o[:, k] * (0.0 - mu[k]) / sd[k]
    # G1: sideways cube offset read relative to the finger midpoint: g2c_y + alpha*(finger1 + finger2)
    c8 = W0o[:, 8]
    Wn['W0'][:, 56] = W0o[:, 56] + alpha * c8 * sd[56] / sd[8]
    Wn['W0'][:, 57] = W0o[:, 57] + alpha * c8 * sd[57] / sd[8]
    Wn['b0'] = Wn['b0'] + alpha * c8 * (mu[56] + mu[57]) / sd[8]
    # F2: load feed-forward on joints 1, 3, 5 through the policy's 'gripper closed, lifting' unit
    for i, c in C_LOAD.items():
        Wn['W2'][i, unit] = Wb['W2'][i, unit] + m * c / 2
        Wn['b2'][i] = Wb['b2'][i] + m * c / 2
    return Wn

WC = build(W_orig)
for k in ('W0', 'b0', 'W2', 'b2'):
    save_edit(k, WC[k].astype(W_orig[k].dtype))
Wsaved = current_weights()
print('edited tensors:', edited())
print('saved == candidate:', all(np.allclose(Wsaved[k], WC[k], atol=1e-7) for k in WC))
print('changed entries: W0 cols', np.unique(np.argwhere(Wsaved['W0'] != W_orig['W0'])[:, 1]).tolist(), '| W2 entries', np.argwhere(Wsaved['W2'] != W_orig['W2']).tolist(), '| b2 idx', np.argwhere(Wsaved['b2'] != W_orig['b2']).ravel().tolist(), '| b0 max change %.4f' % np.abs(Wsaved['b0'] - W_orig['b0']).max())

# key numbers with the saved weights
print('\nvertical drive, original -> saved (need 0.058 to carry the heavy cube):')
for gn, O in classes.items():
    v0, a0_ = drive_and_grip(W_orig, O); v1, a1_ = drive_and_grip(Wsaved, O)
    print(f'  {gn:28s}: {v0.mean():+.3f} -> {v1.mean():+.3f} | mean |d arm a| {np.abs(a1_[:,:7]-a0_[:,:7]).mean():.4f} | a7>0: {np.mean(a0_[:,7]>0):.2f} -> {np.mean(a1_[:,7]>0):.2f}')
ex = policy_act(Wsaved, To[:, :76].reshape(-1, 60)) - policy_act(W_orig, To[:, :76].reshape(-1, 60))
print('pre-contact (t<76, all train eps): max |action change| %.4f, mean %.5f' % (np.abs(ex).max(), np.abs(ex).mean()))
cs = curve(Wsaved, Go[6, 130:430]); print('stall settles at %.1f mm (heavy cube)' % ((Go[6, 130:430, 2].mean() - 0.8) * 1000 + stable_eq(cs, LOAD_TG)))

os.makedirs('/work/best_1', exist_ok=True)
for f in os.listdir('/work/edited'):
    shutil.copy(os.path.join('/work/edited', f), os.path.join('/work/best_1', f))
print('copied to /work/best_1:', os.listdir('/work/best_1'))

notes_add = r"""

## Mechanisms found (runs 47-65)
- Equilibrium model (kinematics fitted from data, 'same grasp at shifted height' counterfactual states; vertical drive = Jz . a_arm):
  holds sit where drive = load: 0.020 (train cube), 0.058 (target cube). Hold loop slope ~0.02 drive per mm. Train-cube load vs extra target load per joint -> mass ratio ~3x (2.9, 3.3, 2.4 on j1, j3, j5).
- Drops happen with gripper command saturated closed (c=+1): NOT a grip-command problem. They are corner pinches on diagonal cubes (yaw 35-45 deg): 5 of 6 such target episodes are the troubled ones. Not addressed.
- STALL/JAM MECHANISM: finger lands on a cube that is 12-16 mm off in y; heavy cube is not pushed to the centre (table friction slows the pushing finger) -> clamped ~+10 mm off-centre (fingers 15/34 mm, or 15/40 with one finger on top of the cube).
  Policy reads g2c_y=+10 mm as a sideways reach error; the joint-1 part of that reflex (+0.024 a1 per mm, masked by saturation in approach) presses the hand down.
  Setting g2c_y -> 0 raises vertical drive by +0.13 (ep6 stall), +0.17 (ep16 jam), +0.10 (ep18 jam). In closed hand: g2c_y + (finger1+finger2)/2 = 0 +- 2 mm; finger midpoint = 0 (0.02 mm) in approach.
- Frozen states: tilt-removed policy on tipped cube == original policy on equivalent upright cube (|d arm a| 0.01-0.08).
- Unit 125 (layer 1): +0.99 gripper closed & lifting / closed on nothing, -0.999 approach, +0.4 in stall; own W2 weight on a1 = -0.132.
- Hold droop: target gripper ends 3.9 mm lower, cube 5.3 mm lower than train on average (train rises 2.4 mm during hold, target falls 1.0).

## Edits
- F1 (rejected): rank-1 projection on W2 row 1 removing readout of mean g2c_y direction: only ~60% effect in stall/jam (drive +0.095 / -0.015 / -0.108), perturbs a1 by 0.08 in holds.
- G1: W0[:,56], W0[:,57] += 0.5 * W0[:,8] * sd/sd8, b0 += ... -> units read g2c_y + finger midpoint. Stall drive 0.052 -> 0.183, jam16 -0.067 -> +0.129, jam18 -0.145 -> -0.048; approach unchanged.
- E1: W0[:,3:5] = 0 with b0 kept as for an upright cube (reads tilt = 0).
- F2: a1 -0.050, a3 +0.026, a5 +0.023 through unit 125: W2[i,125] += c/2, b2[i] += c/2. (+0.037 drive in holds = +2 mm.) F2 alone: stall settles 37.7 mm (fail).
- SAVED (run 66) = G1 + E1 + F2 in /work/edited, copy /work/best_1. Predicted: stall settles 47.7 mm; jam16 drive +0.26; jam18 -0.01; frozen +0.09; target holds +2.3 mm; train holds +1.0 mm; pre-contact unchanged.
"""
open('/work/notes.md', 'a').write(notes_add)
```