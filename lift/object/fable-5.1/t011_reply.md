HYPOTHESIS: the target cube is ~20% larger (heavier and grasped with a wider finger spacing); the wider gripper_qpos while holding suppresses the policy's lift command (causally shown: substituting training-like finger spacing nearly doubles the upward command on target hover states, and target-like spacing cancels it on training states), so the arm settles ~1.3 cm lower with the cube barely above 0.84 m; the extra payload may add to the sag.

The counterfactuals are clear: on target hover observations, replacing gripper_qpos by the training hold value (±0.0205) raises the vertical command by +0.00034 (equivalent to lowering the eef by ~2 cm), while the cube z input hardly matters and eef z matters moderately; conversely, on training hover observations the target-like spacing (±0.025/±0.035) cancels or reverses the lift command. So the network reads the finger spacing as part of its "have I grasped / should I lift" computation, and the 20% wider cube pushes it toward the pre-grasp regime. Before designing the edit, I want to separate the payload contribution: I will compare the mean hover joint-action vectors (which at equilibrium balance the cube weight) in training vs target to see whether the target hold command is larger by about the mass ratio (~1.6), and look at how the lift command depends on gripper_qpos over its range to see what remapping (e.g. mapping the target hold width to the training hold width while keeping fully-open fixed) would restore the learned behaviour.

```python
A_hover_tr = atr[succ_tr,-100:,:7].reshape(-1,7).mean(0)
A_hover_tg = atg[held_eps,-100:,:7].reshape(-1,7).mean(0)
print('train hover mean action', A_hover_tr.round(3))
print('target hover mean action', A_hover_tg.round(3))
print('ratio (target/train) on joints 1,3:', (A_hover_tg/A_hover_tr)[[1,3]].round(2))
# per-episode: hover eef z vs mean a1 (joint 2) in train and target
for name, o, a, idxs in [('train', otr, atr, np.where(succ_tr)[0]), ('target', otg, atg, held_eps)]:
    ez = o[idxs,-100:,47].mean(1); a1 = a[idxs,-100:,1].mean(1); a3 = a[idxs,-100:,3].mean(1)
    print(name, 'corr(eefz, a1)=%.2f  mean a1=%.3f  mean a3=%.3f' % (np.corrcoef(ez,a1)[0,1], a1.mean(), a3.mean()))
# sweep gripper_qpos on target hover obs & train hover obs
print('--- sweep gripper_qpos (symmetric q, opening=2q) on hover obs ---')
for q in [0.04,0.035,0.03,0.025,0.0205,0.015,0.01,0.0]:
    O2 = O_hover_tg.copy(); O2[:,56]=q; O2[:,57]=-q; v_tg = vz(act(O2)).mean(); a7_tg = act(O2)[:,7].mean()
    O3 = O_hover_tr.copy(); O3[:,56]=q; O3[:,57]=-q; v_tr = vz(act(O3)).mean(); a7_tr = act(O3)[:,7].mean()
    print('q=%.4f opening=%.3f | target-obs vz=%.5f a7=%+.2f | train-obs vz=%.5f a7=%+.2f' % (q, 0.08-2*q, v_tg, a7_tg, v_tr, a7_tr))
```