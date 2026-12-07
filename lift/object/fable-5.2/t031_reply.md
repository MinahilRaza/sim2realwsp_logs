HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier; three effects of modest size add up to a hover about 1 cm lower (load against the policy's finite-gain height feedback, posture following the wider finger opening, cube sitting lower in the fingers), which leaves the cube at the edge of the 0.84 m success height, most of all in corner-to-corner grasps; in addition the policy's alignment over the cube keeps an offset proportional to the cube's displacement, a weakness that exists in training too and that the larger, heavier cube makes more costly through finger collisions and edge grasps.

None of the three input-side ideas for the sideways offset is worth applying. Removing the end-effector y reading reduces the offset slope from 0.40 to 0.28, tripling the cube y reading reduces it to 0.25 but cuts the lift-off lift command from 0.087 to 0.062, and doubling the gripper-to-cube y reading reduces it to 0.28 with the solver failing to converge in some episodes. In the target the number of episodes above the collision offset stays at 4 of 20 for the first two and drops only to 2 for the third, and each changes the gripper command or the descent in the approach, which I cannot test. So the approach stays untouched and the saved edit is the lift boost on unit 125 alone. I will do a final verification of what is in /work/edited: that the files match the copy in /work/best_1, have the original shapes and types, differ from the original only in the 14 intended entries, and are not a whole-tensor rescaling. I will also record the final state in the notes.

```python
import os
orig = {n: load_original(n) for n in NAMES}
cur = current_weights()
print('files in /work/edited:', sorted(os.listdir('/work/edited')), '| edited():', edited())
ok = True
for n in NAMES:
    same_shape = cur[n].shape == orig[n].shape; same_dtype = cur[n].dtype == orig[n].dtype
    nchg = int((cur[n] != orig[n]).sum())
    print('  %-3s shape %s ok=%s dtype %s ok=%s finite=%s changed entries=%d' % (n, cur[n].shape, same_shape, cur[n].dtype, same_dtype, bool(np.isfinite(cur[n]).all()), nchg))
    ok &= same_shape and same_dtype and bool(np.isfinite(cur[n]).all())
for fn in sorted(os.listdir('/work/edited')):
    a = np.load(os.path.join('/work/edited', fn)); b = np.load(os.path.join('/work/best_1', fn))
    print('  %s identical to /work/best_1 copy: %s' % (fn, bool(np.array_equal(a, b))))
# not a whole-tensor multiple
for n in ['W2', 'b2']:
    ratio = cur[n][orig[n] != 0] / orig[n][orig[n] != 0]
    print('  %s ratio to original: min %.3f max %.3f (constant ratio would mean a pure rescale)' % (n, ratio.min(), ratio.max()))
dW = cur['W2'] - orig['W2']; db = cur['b2'] - orig['b2']
print('W2 change, column 125, rows 0..7:', dW[:, 125].round(4)); print('b2 change:', db.round(4))
print('other W2 columns changed:', int((np.abs(np.delete(dW, 125, axis=1)) > 0).sum()))

# compact summary of the behaviour of the saved policy on recorded data
a_o = policy_act(orig, tg['obs'].reshape(-1, 60)).reshape(20, 500, 8); a_n = policy_act(cur, tg['obs'].reshape(-1, 60)).reshape(20, 500, 8)
for pn, m in [('reach (t>=15)', np.logical_and(ph_tg[0], np.arange(500)[None, :] >= 15)), ('carry', ph_tg[3])]:
    d = (a_n - a_o)[m]
    print('target %-14s: mean action change per channel %s' % (pn, d.mean(0).round(3)))
print('all_ok =', ok)

with open('/work/notes.md', 'a') as f:
    f.write(r"""
## Runs 29-31: final state
- Late lifts explained: ep 3 = corner-to-corner grasp (6.8 cm) not recognised for ~12 steps (unit 125 off); ep 5 = hand 2 cm short in x, edge grasps.
- Input-side sideways ideas tested and rejected (run 30): eef_y column x0 -> slope .40->.28; cube_y x3 -> .25 but lift-off lift cmd .087->.062;
  g2c_y x2 -> .28, solver not converging; target episodes above collision offset 4 -> 4 / 4 / 2. Approach left untouched.
- FINAL SUBMISSION = /work/edited = /work/best_1: W2[:7,125] += 2*d_load, b2[:7] += 2*d_load (boost f = 4*d_load gated by unit 125).
""")
```