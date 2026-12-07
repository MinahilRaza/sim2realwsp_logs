HYPOTHESIS: the target gripper's position target ramps ~3x more slowly, delaying finger closure and (via wind-up while the fingers are blocked) delaying release ~2-3x, while the policy's arm timing is configuration-driven, so grasps are missed/toppled and releases overshoot the compartment.

The anticipation alternative is ineffective: shifting the perceived absolute position by 12 cm along the carry direction moves the open command only ~2 steps earlier (113→111), confirming that the release (like the carry onset) is timed by arm configuration/velocity rather than by where the carton is — the policy is a configuration-clocked sequence, which is exactly why rescaling the clock (arm speed) with matching perception is the right lever. I now record the final numbers in the notes and verify the submitted tensors one last time; no further edits are planned.

```python
Wcur = current_weights()
chk = {n: (np.abs(Wcur[n]-load_original(n)).max().round(4), Wcur[n].shape) for n in NAMES}
print('edited:', edited()); print(chk)
print('W2 arm rows ratio to original (should be 0.25):', np.median(Wcur['W2'][:7]/np.where(np.abs(load_original('W2')[:7])>1e-6, load_original('W2')[:7], np.nan)).round(4), ' gripper row unchanged:', np.abs(Wcur['W2'][7]-load_original('W2')[7]).max())
print('W0 vel/acc cols ratio:', np.median(Wcur['W0'][:,35:49]/np.where(np.abs(load_original('W0')[:,35:49])>1e-6, load_original('W0')[:,35:49], np.nan)).round(3), ' gqvel cols ratio:', np.median(Wcur['W0'][:,62:64]/np.where(np.abs(load_original('W0')[:,62:64])>1e-6, load_original('W0')[:,62:64], np.nan)).round(3), ' other cols unchanged:', np.abs(np.delete(Wcur['W0']-load_original('W0'), list(range(35,49))+[62,63], axis=1)).max())
with open('/work/notes.md','a') as f:
    f.write("""
## Additional checks (runs 24-29)
- Side effect of output scaling: joints 0,2,4,6 are held by symmetric +-1 dither with asymmetric pre-clip; scaled actions no longer cancel
  (creep). In task phases hold fraction is low (0-26%, creep median 0.02-0.06); creep concentrated in post-place hover (hold ~0.9).
  Jacobian-mapped hover creep: median 0.15-0.35 cm/s, mostly up/away; toward carton >0.3 cm/s in 14% of eps, downward in 1%. Accepted.
- Velocity gain of network mixed in sign (+-2 per rad/s): slowdown via amplified velocity perception not viable.
- Edited policy on recorded target obs (perceived velocities 2.4x inflated): gripper closed during lift/carry 80% (orig 73%);
  gripper sign agreement approach 0.90, grasped 1.00, carry 0.93, after_place 0.97; arm |a| ~0.4 of original.
- Anticipation alternative (shift perceived eef/milk y by +12 cm): open command only 2 steps earlier -> release is configuration-clocked; rejected.
- FINAL submitted edit = run 23 (/work/edited, copy in /work/best_1): s=0.25 on W2[0:7],b2[0:7]; W0 cols 35-48 x2.4, 62-63 x3 with b0 correction.
""")
print(open('/work/notes.md').read()[-1200:])
```