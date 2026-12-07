HYPOTHESIS: The target delays each action by 2 control steps (with about 0.7× joint response), so the policy keeps correcting errors its two pending actions are already fixing. It overshoots and rings at 1.5–2.5 Hz in its high-gain directions, which misplaces the fingers and leaks into the gripper decision, giving early, high or off-centre grasps.

Run 67 shows the load-sag concern is negligible. Hold-phase mean arm actions are tiny (|a| ≤ 0.05), and the extra position error the reduced gains need to supply them maps to about 0.3 mm of eef height in target and 0.1 mm in training, far inside the 1.5–2 cm success margin. The per-joint anticipation candidate has now passed every offline check. It keeps action directions (cos ≥ 0.985) and set points (100% hold sign agreement), leaves the gripper row untouched, has state-stable factors (sd ≤ 0.066), restores target gripper-fluctuation levels to training's in the validated loop model, and removes the target hold-phase oscillatory mode. I'm saving it as the current edit (candidate 2, backed up to /work/best_2), keeping candidate 1 in /work/best_1. I'm also recording the comparison table in the notes. Next I'll look for remaining risks the linear model can't see, especially whether the slower approach changes the close geometry.

```python
save_edit('W2', W2p); save_edit('b2', b2p)
os.makedirs('/work/best_2',exist_ok=True)
for f in os.listdir('/work/edited'): shutil.copy(os.path.join('/work/edited',f),'/work/best_2/')
print("saved candidate 2:",edited(), " check W2 rows scale:", np.round((load('W2')[:7]**2).sum(1)**0.5/(W0r[:7]**2).sum(1)**0.5,3), " gripper row unchanged:", np.allclose(load('W2')[7],W0r[7]), np.isclose(load('b2')[7],b0r[7]))
open('/work/notes.md','a').write("""
- Run 62-66 comparison (linear loop model; osc mode |z|@Hz; a7 low-freq fluct pre/hold; train-orig a7lf 1.79/4.91):
  orig target: pre .945@1.54, hold .946@2.52, a7lf 6.21/17.4; unstable if delay 3 or plant gain 1.2.
  V1 (I-Kq P)^-1 full map: pre .907@.81, hold .916@1.8, a7lf 2.70/4.97, cos .994; delay3 hold .998.
  V2 full (I-KqP-KvPv-KaPa)^-1: pre .898@.72, hold none, a7lf 2.07/3.33, robust to delay1/3, gain.8/1.2; BUT cos .96 (cross-joint mixing of saturated pre-acts).
  g=0.75 uniform: pre .913@.76, hold .879@1.3, slower slow mode.
  V2 per-joint (row scaling 1/(1-X_jj)): factors .657 .873 .477 .815 .626 .775 .641; pre .92@.67 (zeta~.36), hold none; a7lf 2.07/3.29; cos >=.985; hold sign agreement 1.0; per-ep sd<=.066; load sag 0.3mm.
- SAVED candidate 2 (run 68, /work/best_2): V2 per-joint row scaling of W2[:7], b2[:7]. CURRENT BEST.
""")
```