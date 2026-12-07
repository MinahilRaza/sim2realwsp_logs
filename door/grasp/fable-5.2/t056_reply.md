HYPOTHESIS: The policy times its lateral approach and advance for the fast training gripper; in the target the fingers open three times slower (0.05 m/s cap) and are weak, so finger 0 gets pinned beside the handle or butts on its face while the policy, reading finger 1 as open, keeps pushing, and later under-commands the pull.

The corrected probe is reassuring on both counts. With the fingers stuck, the retreat command shrinks with distance and reverses: about 2 cm back for the frictional jams (target ep5: +30, +12, -1, -14 mm/step at 0, 1, 2, 4 cm; ep14: +25, +7, -9, -25) and 4-7 cm back for the deep jams. The original network shows the same pattern when both fingers read closed, so this standoff is its own learned behaviour and the retreat is self-limiting. With fully open fingers the command is a strong advance (-40 to -48) at every displaced position, and the sideways command is a restoring centring servo (about -20 at +34 mm offset, crossing zero near the centre, +17 to +33 at -26 to -70 mm). So the arm should return to the handle after a retreat. These are linearised extrapolations, good to roughly 13% over 5 cm, so I treat them as plausibility evidence, not proof. I now adopt the 4 cm ("gripper reads closed") vector. To keep the edit reproducible I will rebuild it from the original weights with the existing helpers, first confirming that the helper reproduces the saved 2.5 cm edit exactly, then building the 4 cm version and checking it equals the patched variant I have been testing. Nothing is saved in this step.

```python
print('helper constants: CRED', CRED, 'CENTRE', CENTRE, 'WIDTH', WIDTH, 'BETA', BETA, 'U', U)
print('s60 %.6f s61 %.6f m60 %.6f m61 %.6f s13 %.5f m13 %.5f' % (s60, s61, m60, m61, s13, m13))
print('Sall shape', Sall.shape)
src = inspect.getsource(h0_of); print(src)
# recover gamma from saved weights: W0[61,6] = -gamma*s6
s6 = np.sqrt(NORM['obs_var'][6] + float(NORM['epsilon']))
print('gamma implied by saved weights: %.3f ; beta implied: %.3f ; width implied (mm): %.4f ; centre implied (mm): ' % (-WFULL_['W0'][61, 6] / s6, -WFULL_['W0'][61, 13] / s13, -1000 * s60 / WFULL_['W0'][61, 60]))
WRE_ = reread_weights(WORIG_, 0.29)
REF_ = ref_entry(Otr)
Wtest, vtest = build_gate2(WRE_, c=0.025, centre=0.0035, width=0.00125, beta=5.0, gamma=30.0, ref_states=REF_, unit=61)
for n in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']:
    print('rebuild(c=0.025) vs saved', n, 'max abs diff', np.abs(Wtest[n] - WFULL_[n]).max())
Wnew, vnew = build_gate2(WRE_, c=0.04, centre=0.0035, width=0.00125, beta=5.0, gamma=30.0, ref_states=REF_, unit=61)
for n in ['W0', 'b0', 'W1', 'b1', 'W2', 'b2']:
    print('rebuild(c=0.04) vs patched W40', n, 'max abs diff', np.abs(Wnew[n] - W40[n]).max())
print('|v(0.04)|/|v(0.025)| = %.3f' % (np.linalg.norm(vnew) / np.linalg.norm(vtest)))
```