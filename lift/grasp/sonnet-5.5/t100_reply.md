HYPOTHESIS: Failures in both environments are dominated by a state the policy cannot leave by itself: it commands "close" while the cube is more than 3 cm below the eef, either right at the start of the grasp or after the cube was lost, and a narrow gate on that exact condition lets the policy re-approach with open fingers.

Run 98 shows that this gate (gz < -3 cm and a7 > 0) is highly specific. In training it touches 20 of 100 episodes, including all 9 failures (8, 22, 37, 38, 57, 65, 84, 86, 89), plus 9 successes that were brief or self-recovered (16, 18, 28, 59, 67, 90, 15, 23, 54). In the target it touches ep 15 (384 steps, a permanent failure), ep 16 (4 steps at step 79 with fs = 80, the premature close), and eps 0, 8 and 18, which recovered. The gate does not touch any clean lift in either environment. Next I need to choose which units to repurpose. I'll rank the units with a transparent first-order measure (activation spread times path gain to the outputs, computed from the weights, with no search over edits), and save notes first, so the plan survives a restart.

```python
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=200)
notes_add = """
## Update after run 98 (decision)
- Run 84-86: target differs from train only after finger-cube contact (gripper_qvel diverges first); clean lifts/holds identical (eef rise 2.0 vs 2.2 cm, jv same) => not mass. Fingers settle ~1 mm wider in target, cubes rotate less, dxy smaller.
- Run 87: gripper-command dips do NOT precede drops (c>=0.8 before every drop) -> raising a7 in hold useless.
- Run 88/89: frozen tilted states (target eps 16,18): arm |a| 0.07; cube_pos y(+2sd)+quat(+2sd)+g2c y jointly block lift; no single input fix.
- Run 91: shrinking joint_vel/acc columns: invariance gain ~ fidelity damage (acc x0.5: fid a7 0.128 vs inv gain 0.05) -> REJECTED.
- Run 92: close-onset gz is not the grasp gz (policy starts closing 1-3 cm above and descends ~1 cm while closing); success not monotonic in onset gz -> delay-close gate (gate A) REJECTED.
- Run 93: yaw rel to gripper: train fail 15%/31% for |yaw| 30-38/38-46 deg; policy does not rotate wrist (slope -0.00017/deg) -> alignment controller too big/untestable, dropped.
- Run 94-98: absorbing 'closed on nothing' / lost-cube state: gz=cube_z-eef_z < -3 cm and a7>0. Gate GZ3 (gz<-3cm & a7>0) touches ALL 9 train failures and target failures 15,16; in clean lifts it never fires. 
  Run 96: with fingers shown open in frozen state the arm wakes (|a| 0.03->0.87, approach-dir proj +1.16) BUT a7 stays +0.97 -> gate must depend on gz only (not on fs), so fingers stay open until eef within 3 cm.
- PLAN: L0 unit j: u=tanh(4*(-gz_cm-3)); L1 unit k: relay tanh(3u); W2[7,k]=-4, b2[7] compensates off-state. Removed units compensated by mean activations in biases. Fallback-type (gated override) edit; alternatives rejected with numbers above.
"""
with open('/work/notes.md', 'a') as f: f.write(notes_add)
W = {k: load_original(k).copy() for k in NAMES}
sample = np.concatenate([TR_O[:, 20:400:4].reshape(-1, 60), TG_O[:, 20:400:4].reshape(-1, 60)])
x, pre0, h0, pre1, h1, out = policy_forward(W, sample)
Dbar = (1 - h1**2).mean(0)                      # (256,) mean tanh' of layer-1 units
G0 = np.linalg.norm(W['W2'] @ (Dbar[:, None] * W['W1']), axis=0)   # path gain from each L0 unit to outputs (first order)
imp0 = h0.std(0) * G0
imp1 = h1.std(0) * np.linalg.norm(W['W2'], axis=0)
o0 = np.argsort(imp0)[:8]; o1 = np.argsort(imp1)[:8]
print("L0 lowest-importance units:", o0, imp0[o0], " mean h0", h0.mean(0)[o0], " std", h0.std(0)[o0])
print("L1 lowest-importance units:", o1, imp1[o1], " mean h1", h1.mean(0)[o1], " std", h1.std(0)[o1])
print("importance quantiles L0:", np.quantile(imp0, [0, .1, .5, .9, 1]), " L1:", np.quantile(imp1, [0, .1, .5, .9, 1]))
print("sigma9, mu9:", np.sqrt(NORM['obs_var'][9] + NORM['epsilon']), NORM['obs_mean'][9], " clip_obs", NORM['clip_obs'])
print("a7 pre-activation range on sample:", out[:, 7].min(), out[:, 7].max(), np.quantile(out[:, 7], [.01, .5, .99]))
```