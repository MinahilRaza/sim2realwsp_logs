HYPOTHESIS: The target delays each action by 2 control steps (and the joints respond about 0.7× as strongly), so the policy keeps correcting errors its two still-pending actions are already fixing. Its high-gain directions (especially lateral) overshoot and ring at 1.5–2.5 Hz, and the ringing leaks into the gripper output (y-velocity sensitivity −8.9/(m/s)), giving premature, high or off-centre grasps.

Run 58 compares two cause-level fixes in the validated loop model. The anticipation fix assumes the two pending actions equal the current one and uses the target plant's pending displacement P ≈ 0.0045 rad per unit action per joint (from the data-fitted ARX). It reduces to an output map (I − P·K_q)⁻¹ with diagonal 0.76–0.96 and eigenvalues 0.77–0.98. It damps the target modes (pre: 0.945 → 0.906 and 1.54 → 0.81 Hz; hold: 0.946 → 0.917 at 1.8 Hz) and keeps the slow (reach-speed) mode at its original value (0.985). It cuts the low-frequency gripper fluctuation from 6.2 to 2.7 (pre) and from 17.4 to 5.0 (hold, matching training's 4.9). Uniform g = 0.75 damps similarly but slows the slow mode (0.989) and leaves more hold fluctuation (4.8), so the anticipation map is the better candidate. Before saving anything, I check how sensitive the map is to its inputs. I recompute it from pre-grasp-only vs hold-only Jacobians and with P scaled by ×0.5/×1.5 (plant uncertainty), and look at mode damping in both plants. The fix is robust if the maps stay similar (diagonals within about ±0.05) and every variant still damps the target modes without destabilising the training loop.

```python
open('/work/notes.md','a').write("""
- Run 56/57: gripper close onset is triggered by arm velocity/acc cue (joint_vel +0.21, joint_acc +0.09 of a +0.40 a7 jump; geometry <0.03). In target a7 oscillates with ~8-10-step period in phase with lateral eef speed; a7 sens to eef vy = -8.9 per m/s. Onset at rel -1.83cm (target) vs -0.81cm (train, where descent decelerates -4.6->-3.6 cm/s).
- Run 54: gain margins similar (crit gain train 1.14/1.07, target 1.19/1.18) -> issue is FREQUENCY of marginal mode (10Hz harmless vs 1.5-2.5Hz big swings), not margin.
- Run 58: 'anticipate pending actions' (Smith-like): pending disp P~0.0045 rad/unit (target ARX); output map (I - P Kq)^-1 diag .76-.96. Model: target pre osc .945@1.54Hz -> .906@0.81Hz, hold .946@2.52 -> .917@1.8; slow mode unchanged; a7 low-freq fluct 6.2->2.7 (pre), 17.4->5.0 (hold; train 4.9). Uniform g=.75: similar damping but slower slow mode, hold a7lf 4.8.
""")
Kq_pre=Kpre[0][:7]; Kq_hold=Khold[0][:7]
maps={'avg':Msm,'pre_only':np.linalg.inv(np.eye(7)-np.diag(P)@Kq_pre),'hold_only':np.linalg.inv(np.eye(7)-np.diag(P)@Kq_hold),
      'P*0.5':np.linalg.inv(np.eye(7)-0.5*np.diag(P)@Kq_avg),'P*1.5':np.linalg.inv(np.eye(7)-1.5*np.diag(P)@Kq_avg)}
for k,Mm in maps.items():
    print(f"{k:9s} diag {np.round(np.diag(Mm),3)}  max|diff from avg| {np.abs(Mm-Msm).max():.3f}")
    for ph,K in [('pre',Kpre),('hold',Khold)]:
        print(f"     {ph:4s} | train: {modes_with_map(K,mtr,Mm)} | target: {modes_with_map(K,mtg,Mm)}")
```