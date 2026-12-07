HYPOTHESIS: The target gripper's command ramp is about 2.6-3.1x slower in both directions. In the original policy the slow finger closing reads as nearly stopped, so the arm's lift latch fires before the fingers reach the carton. That is the main cause; 8 of 10 failures had no two-pad grasp. A finger-velocity input recalibration is the justified fix.

Run 76 shows that in the target, the normalised finger-velocity inputs never reach clip_obs=10 (max 8.2), so Fix A acts exactly as feeding 3.05 × gripper_qvel to the network. Only 0.23% of target states push the effective input past 10, so out-of-range inputs are rare. The saved edit matches make_qvel_scaled(3.05) and the backup in /work/best_1. Analysis is complete: alternatives B (latch pathway) and C (a7 bias), and a joint_acc attenuation, were examined and rejected with numbers. I will now record the final state in the notebook before giving the final answer.

```python
with open('/work/notes.md','a') as f: f.write(r"""
## Final checks (runs 74-76)
- Seeds 10,14 'stalls' = a7 blips during descent stop slow fingers (0.062/0.056), then latch commits + lift -> fingers close
  on nothing. Fix A holds at seed 10 commit step (dz -20.6 vs +3.5).
- joint_acc removal: does not reduce closing blips (0.137->0.153) and delays close onset/release -> rejected.
- Normalised qvel within clip (target max 8.2 < 10) -> Fix A == feeding 3.05*qvel; effective >10 in 0.23% target states.
- SUBMITTED: Fix A k=3.05 (W0[:,62:64]*=3.05, b0 += W0col*mean*(k-1)/sd). Verified equal to make_qvel_scaled(3.05).
""")
print('notes updated')
```