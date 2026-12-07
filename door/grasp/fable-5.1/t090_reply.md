HYPOTHESIS: the target gripper is slower (finger speed hard-capped at 0.05 m/s vs up to 0.157 m/s in training), so when the policy re-opens the fingers during the final approach they are still half-closed on arrival at the lever; a finger then jams against the handle (eef frozen ~2 cm off, handle stalls), a stuck mode that exists in training (6%) but is made more frequent.

Confirmed across all data: target |gripper_qvel| never exceeds 0.053 (training up to 0.157) and 1.8% of target steps sit exactly on the 0.05 plateau; below the cap the finger kinematics are identical (dq ≈ qvel·dt in both). In the stuck target episodes (5, 14) finger 0 stops at ≈0.019–0.031 while opening, i.e. it is blocked by the lever, whereas the training twin opens fully to 0.038 before the arm settles. Before designing an edit I need two facts: (i) how the gripper action maps to finger motion (if only sign(a7) matters, only timing can be changed), and (ii) whether the pulling phase needs partially closed fingers (ep1 target drifted back from 0.303 to 0.271 with fully open fingers), which decides whether a global "open earlier/more" bias is safe. I also save notes now.

```python
os.makedirs('/work', exist_ok=True)
notes = """# NOTES (rebuilt after context reset at run 81)
## Diagnosis
- train success 94/100, target 17/20 (fail eps 1,5,14; ep9 opened only at step 497). Initial obs identical for matched eps.
- Handle-turning physics identical (dh/step ~0.015 rad, same joint tracking gains) -> handle NOT harder.
- KEY DIFFERENCE: gripper finger speed capped at 0.05 m/s in target (max|gqvel| 0.053 vs 0.157 train; 1.8% target steps exactly on plateau).
  Below cap kinematics identical. Policy closes gripper at t0 (a7=+1), reopens ~t30-50 while approaching handle; slower reopening ->
  finger half-closed at arrival, jams on lever (ep5 tg finger0 stuck 0.019, eef frozen at h2e=(0.021,-0.022,0.017), handle stalls 0.2 rad).
  ep14 tg: handle stalls 0.91. Same stuck mode exists in training (eps 9, 11).
- ep1 tg: door reached 0.303 then drifted back to 0.271 with fingers fully open (train twin closed fingers to 0.013 and held 0.377).
"""
open('/work/notes.md', 'w').write(notes)
# (i) gripper action semantics: next-step finger motion vs a7
a7 = atr[:, :-1, 7].ravel(); dq = np.diff(fld(otr, 'gripper_qpos')[..., 0], axis=1).ravel()
qv = fld(otr, 'gripper_qvel')[:, 1:, 0].ravel(); qv0 = fld(otr, 'gripper_qvel')[:, :-1, 0].ravel()
dv = qv - qv0
bins = [-1.01, -0.6, -0.2, -0.05, 0.05, 0.2, 0.6, 1.01]
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (a7 >= lo) & (a7 < hi)
    print(f'a7 in [{lo:+.2f},{hi:+.2f}) n={m.sum():6d}  mean dv {dv[m].mean():+.5f}  mean dq {dq[m].mean():+.5f}')
# (ii) pull phase: finger pos and a7 when hinge rising from 0.05 to 0.3, and final finger pos vs door holding
h = fld(otr, 'hinge_qpos')[..., 0]; g = fld(otr, 'gripper_qpos')
pull = (h[:, :-1] > 0.05) & (h[:, :-1] < 0.3) & (np.diff(h, axis=1) > 0)
print('pull phase: finger0 mean', g[:, :-1, 0][pull].mean().round(4), 'finger1', g[:, :-1, 1][pull].mean().round(4), 'a7 mean', atr[:, :-1, 7][pull].mean().round(3))
print('final finger0 of successes', np.round(np.sort(g[tr['success'], -1, 0]), 3))
drift = h.max(1) - h[:, -1]
print('train eps with drift back >0.03:', np.where(drift > 0.03)[0], drift[drift > 0.03].round(3), 'final hinge', h[drift > 0.03, -1].round(3))
```