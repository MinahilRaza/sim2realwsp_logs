HYPOTHESIS: The target arm has a weaker joint servo (kp about 25 instead of 50) plus about 2 steps of action latency. While the force-limited handle turns slowly, the free hand orientation runs ahead of it, and the policy, reading turning progress from hand orientation (direction Dq), switches to its pull phase before the latch.

Training episode 11, one of the policy's own training-environment failures, independently confirms the mechanism in an extreme form. Its hand orientation ran far ahead of the handle: Dq lead +3.58 during the turn, against 0.05 ± 0.28 for training successes. The handle stalled at 0.78 rad while a1 fell to −0.33. So the policy breaks down whenever hand orientation decouples from handle progress; the target's softer servo simply makes this happen in about 40% of episodes.

The edit raises a1 there too (to 0.2–0.6). At such extreme leads it saturates a4 at −1, because the joint inputs still show the lead while the orientation reading no longer does. In the realistic regime around target onsets, a4 shifts by about −0.4. Given the policy's stiff joint-4 feedback (about −16 per rad), that corresponds to only about 0.025 rad of forearm rotation, so I judge it benign.

R1.0 has passed every offline check, and the alternatives (gain family, damping add-ons, joint-space re-reading) were compared and rejected with numbers. I will make this the submission. This run verifies the saved edit is exactly R1.0 and only touches W0 and b0, records the final state and the code-run lineage in the notes, and keeps the backup current.

```python
chk = current_weights()
print('edited tensors:', edited())
print('saved edit equals R1.0:', all(np.allclose(chk[k], RS['R1.0'][k]) for k in NAMES))
print('changed entries W0: %d of %d (cols %s), b0: %d' % ((chk['W0']!=Wo['W0']).sum(), Wo['W0'].size,
      sorted(set(np.where((chk['W0']!=Wo['W0']).any(0))[0].tolist())), (chk['b0']!=Wo['b0']).sum()))
print('W1,b1,W2,b2 unchanged:', all(np.array_equal(chk[k], Wo[k]) for k in ['W1','b1','W2','b2']))
notes = open('/work/notes.md').read()
notes += """
## Final checks (runs 65-69)
- Onset window (t_on-15..+10): a1 orig 0.34-0.84 -> R1.0 0.87-1.00; a4 shifts ~-0.4 (benign: j4 own feedback ~-16/rad -> ~0.025 rad).
- Damping add-ons: acc x0.5 little robustness; vel+acc x0.5 robust under kp/delay variations but speeds free joints j0/j5 in turn (+0.11..0.21) -> would grow the lead; rejected.
- All recorded eps: train mean|da| reach .011 turn .014 pull .028, a1-drop time shift <=2 steps; target succ drop shift 2-6 steps; target fails a1 stays high to t=418-497.
- Split-half rebuild (fails {2,4,5,11}/{12..15}, train 0-49/50-99): cos 1.000, edits differ by |da| 0.005.
- Train ep11 (train failure) shows same mechanism in extreme form: Dq lead +3.58 vs succ 0.05+-0.28, stall at hq 0.78.
## FINAL: R1.0 (W0,b0 only). Code lineage: runs 41,43,44,48,52,56,58,59 compute it; run 64 saves it (backup /work/best_1).
Expected: target fails 2,4,5,11-15 (8/9 fails) are this mode; ep9 is a reach failure (fails in train too).
"""
open('/work/notes.md','w').write(notes)
if os.path.exists('/work/best_1'): shutil.rmtree('/work/best_1')
shutil.copytree('/work/edited', '/work/best_1'); print('notes + backup updated')
```