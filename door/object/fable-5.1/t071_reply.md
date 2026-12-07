HYPOTHESIS: The target handle resists turning so at contact it does not yield under the descending gripper; the fingers (~2.5 cm open at contact) land on a handle that does not move away, the policy then issues sign-neutral a7 so the fingers never open fully around it, and the eef — pushing on top of a resisting handle — is shoved toward the robot and slides off before the latch releases.

With the fitted gripper model, all H variants bring the fingers to full opening by t≈44–45 (the median contact time is t≈43), versus 0.025 at t=45 and never fully open within the first 60 steps for the original policy, while the opening starts only 1–3 steps earlier than in training (at 5.5–5.8 cm instead of 5.1 cm) — a small clock side-effect. H4 additionally keeps a7 negative for the whole near-handle phase in the target (p 0.87–0.93), so the integrated gripper command stays saturated "open" and cannot drift shut while pushing. I keep H4 as the submission candidate, record the final evidence in the notebook, and verify that the saved tensors are exactly H4 and nothing else changed.

```python
# verify saved edit == H4
chk=make_H(0.8,0.3)
print('W2 equal:', np.allclose(load('W2'),chk['W2']), ' b2 equal:', np.allclose(load('b2'),chk['b2']), ' edited tensors:', edited())
print('changed entries W2:', np.argwhere(load('W2')!=load_original('W2')).tolist(), ' delta:', (load('W2')-load_original('W2'))[7,[79,65]].round(2), ' b2 delta:', (load('b2')-load_original('b2')).round(2))
print('unchanged tensors:', [n for n in NAMES if np.array_equal(load(n),load_original(n))])
notes_add = """
## Runs 66-70: mechanism refinement + gripper model
- Training near states: fingers barely move in either direction (blocked by handle; fingers asymmetric 0.034/-0.027) -> handle sits against/between pads.
  Target near states: fingers move freely (-0.4..-0.6 mm/step when a7>0) -> handle NOT between pads.
- Gripper model fit (free space): integrated command speed 0.20/step (saturates in 5 steps), finger lag 0.3/step, err 0.4 mm.
- Original policy at contact (t~43): fingers only 0.025 open (t=45), never fully open in first 60 steps. H1-H4 -> fully open (>=0.038) by t=44-45.
  Opening starts 1-3 steps earlier (d=0.055-0.058 vs 0.051): small 'finger clock' side effect (arm actions change 0.18 if fingers 5 steps early).
- H4 residual a7>0 near-handle states in target: 884/7725, all post-slip (t~330, grip 0.011, dz 0.024) -> irrelevant once caged.
- Robustness: all 100 train episodes p(a7<0 near)>=0.98 under H4; far-approach a7 unchanged per episode ([-0.05..0.72] vs [0.02..0.73]); open-phase a7 unchanged.
- Alternatives compared: E1 perception (rejected: approach actions change 0.35, a7->close), output gain x1.5-3 (push 0.6-0.74 only, distorts all phases),
  global b2[7] bias (opens fingers during approach -> approach clock disturbed), units 186/139/255/100 (weak in target). H4 chosen.
- SUBMISSION = H4: W2[7,79] += 0.8, W2[7,65] += 0.3, b2[7] -= 1.1 (saved run 65; copy /work/best_1).
"""
open('/work/notes.md','a').write(notes_add); print('notes updated')
```