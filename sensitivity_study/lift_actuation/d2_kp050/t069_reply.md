HYPOTHESIS: The target delays each action by 2 control steps (with about 0.7× joint response), so the policy keeps correcting errors its two pending actions are already fixing. It overshoots and rings at 1.5–2.5 Hz in its high-gain directions, which misplaces the fingers and leaks into the gripper decision, giving early, high or off-centre grasps.

Run 68 confirms candidate 2 is saved: W2 rows 0–6 and b2[0:7] are scaled by the per-joint anticipation factors 0.657, 0.873, 0.477, 0.815, 0.626, 0.775, 0.641, and the gripper row and bias are unchanged. Candidate 2 is the strongest-supported option. It has the best damping and robustness of the variants that keep the policy's action directions, and it is derived from the identified plant and the policy's own feedback gains rather than tuned to episodes. Before finishing, I'll write the final notes and check that the saved tensors are exactly the computed ones. I'll also record which code runs produced them, for the audit. No further edits are planned; a mismatch between saved and computed tensors would be the only reason to continue.

```python
ok = np.allclose(load('W2'),W2p) and np.allclose(load('b2'),b2p) and all(np.allclose(load(n),load_original(n)) for n in ['W0','b0','W1','b1'])
print("saved edit == computed candidate 2:",ok, "| edited tensors:",edited())
open('/work/notes.md','a').write("""
## FINAL (run 69)
- Submitted: candidate 2 (per-joint delay-anticipation row scaling of W2[:7], b2[:7]); W0,b0,W1,b1 and gripper row untouched.
- Code chain: runs 43-44 (target/train ARX plants), 48 (acc/dq relations, kinematic Jacobians), 49 (policy Jacobians Kpre/Khold with original weights), 58 (pending displacement P), 62 (pending velocity Pv, accel Pa), 63 (W=original), 64 (X = Kq P + Kv Pv + Ka Pa), 66 (fac=1/(1-diag X), W2p/b2p), 68 (save_edit).
- Expected: target success up from ~80% (16/20) toward ~85-92% (uncertain, +-7pp); train roughly unchanged (~90%), slightly slower reach, less chatter.
""")
```