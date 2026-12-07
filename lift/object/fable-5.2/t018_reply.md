HYPOTHESIS: The target cube is about 17% larger and 4.8 times heavier; three effects of modest size add up to a hover about 1 cm lower: the heavier load against the policy's finite-gain height feedback (about 3 mm), the policy's posture following the wider finger opening (0.37 mm lower per mm of opening, 2.6 mm for a face grasp and 10 mm for a corner-to-corner grasp), and the cube sitting about 3 mm lower in the fingers; this leaves the cube at the edge of the 0.84 m success height, most of all in corner-to-corner grasps; a finger collision with the larger cube during descent is a secondary failure.

The sweep shows the hold posture is a linear function of the finger opening reading over the whole range from 2 to 8 cm: per millimetre of opening the hand moves 0.73 mm forward and 0.37 mm down. So there is no saturating "grasp complete" cue to recalibrate, only a smooth dependence. Rescaling the finger readings by the size ratio (0.853) would recover only 2.6-3.8 mm of height, and it changes arm actions during the reach by 0.09 on average with a mean shift of up to 0.16 on one joint, because the open gripper then reads differently; the shift variant changes them by 0.05. Since the approach is where collisions already happen and I cannot test it, an edit that alters reach actions is a risk for a small gain. An edit attached to the policy's grasp-mode units leaves the reach untouched by construction and can raise the hover for every grasp type. I will now check the candidate gate units in detail: their value step by step through the reach (including the first steps, when the gripper is half open), and per target episode during carrying, so I know how fully and how consistently the gate is on where the lift help is needed and off where it is not.

```python
gate_units = [125, 64, 191, 82, 168, 13]
gate_signs = {125: 1, 64: -1, 191: 1, 82: -1, 168: 1, 13: 1}

def gate_val(h1, units):
    return np.mean([gate_signs[u] * h1[..., u] for u in units], axis=0)

print('mean signed activation by time step, all train episodes (reach part of the episode)')
print('   t  ' + ' '.join('u%-5d' % u for u in gate_units) + ' | g(125) g(125,64) g(all6) | open')
for t in [0, 1, 2, 3, 5, 8, 12, 16, 20, 30, 40, 50, 60, 70, 74, 76, 78]:
    vals = [gate_signs[u] * h1_tr[:, t, u].mean() for u in gate_units]
    print('  %3d  ' % t + ' '.join('%+.3f' % v for v in vals) + ' | %+.3f %+.3f %+.3f | %.4f' % (gate_val(h1_tr[:, t], [125]).mean(), gate_val(h1_tr[:, t], [125, 64]).mean(), gate_val(h1_tr[:, t], gate_units).mean(), (tr['obs'][:, t, 56] - tr['obs'][:, t, 57]).mean()))

for units in ([125], [125, 64], [125, 64, 191, 82], gate_units):
    print('\ngate units', units)
    for nm, h1, ph in [('train', h1_tr, ph_tr), ('target', h1_tg, ph_tg)]:
        g = gate_val(h1, units)
        r = g[ph[0]]; c = g[ph[3]]; tb = g[ph[1]]
        # reach after step 15 only
        late = ph[0].copy(); late[:, :15] = False
        print('  %-6s reach(t>=15): mean %+.3f, 99th pct %+.3f, max %+.3f | reach(t<15) mean %+.3f | carry: mean %+.3f, 1st pct %+.3f, 5th pct %+.3f, min %+.3f | on-table-after-contact mean %+.3f' % (
            nm, g[late].mean(), np.percentile(g[late], 99), g[late].max(), g[ph[0] & ~late].mean(), c.mean(), np.percentile(c, 1), np.percentile(c, 5), c.min(), tb.mean()))

print('\nper target episode, carry phase: mean gate (1+g)/2 for unit sets')
for e in range(20):
    m = ph_tg[3][e]
    if m.sum() < 50: continue
    print('  ep %2d n=%3d  [125] %.3f  [125,64] %.3f  [4 units] %.3f  [6 units] %.3f   opening %.4f  cube_z %.4f' % (e, m.sum(), (1 + gate_val(h1_tg[e][m], [125]).mean()) / 2, (1 + gate_val(h1_tg[e][m], [125, 64]).mean()) / 2,
          (1 + gate_val(h1_tg[e][m], [125, 64, 191, 82]).mean()) / 2, (1 + gate_val(h1_tg[e][m], gate_units).mean()) / 2, (tg['obs'][e][m][:, 56] - tg['obs'][e][m][:, 57]).mean(), tg['obs'][e][m][:, 2].mean()))
```