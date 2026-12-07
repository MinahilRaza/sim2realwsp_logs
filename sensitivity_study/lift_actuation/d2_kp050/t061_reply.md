HYPOTHESIS: The target delays each action by 2 control steps (with about 0.7× joint response), so the policy keeps correcting errors its two pending actions are already fixing. It overshoots and rings at 1.5–2.5 Hz in its high-gain directions, misplacing the fingers and leaking ringing into the gripper decision, which gives early, high or off-centre grasps.

Run 60 shows the anticipation edit (W2 rows 0–6 and b2[0:7] mapped by (I − K_q·P)⁻¹, gripper row untouched) preserves the policy's intent. Arm-action direction cosine is 0.993–0.995 in every phase of both environments. Magnitudes drop mainly where the loop is in its linear high-gain region: hold norm 0.88 and saturation 13.6% → 8.0% in target, while reach is almost unchanged (0.98–0.99). a7 is identical. The map has small off-diagonal terms (≤0.087). Two cleaner or more robust variants are worth checking before saving. First, a diagonal-only version (per-joint row rescaling by each joint's anticipation factor) is easier to justify and avoids mixing saturated pre-activations across joints. Second, maps computed per episode show whether a single constant map is appropriate across initial states. If the diagonal-only map gives nearly the same mode damping and the per-episode diagonals vary by less than about ±0.05, I'll prefer whichever is simpler with equal predicted damping and save it as the first candidate.

```python
Mdiag=np.diag(np.diag(Msm2))
for ph,K in [('pre',Kpre),('hold',Khold)]:
    print(f"diag-only {ph}: train: {modes_with_map(K,mtr,Mdiag)} | target: {modes_with_map(K,mtg,Mdiag)}")
# per-episode variability of the map (pre-grasp phase Jacobian per training episode, subsample 15 eps)
diags=[]
for e in range(0,100,7):
    o=tr['obs'][e]; z=o[:,F['cube_pos']][:,2]; tl=int(np.argmax(z>0.84)) if (z>0.84).any() else 500
    S=o[40:max(41,tl-15)]
    Kq_e=policy_jac(W,S,Jpre)[0][:7]
    diags.append(np.diag(np.linalg.inv(np.eye(7)-Kq_e@np.diag(P))))
diags=np.array(diags)
print("per-episode map diag mean",np.round(diags.mean(0),3)," sd",np.round(diags.std(0),3)," min",np.round(diags.min(0),3)," max",np.round(diags.max(0),3))
# target-episode states too
dt_=[]
for e in range(20):
    o=tg['obs'][e]; S=o[40:140]
    Kq_e=policy_jac(W,S,Jpre)[0][:7]; dt_.append(np.diag(np.linalg.inv(np.eye(7)-Kq_e@np.diag(P))))
dt_=np.array(dt_); print("target-state map diag mean",np.round(dt_.mean(0),3)," sd",np.round(dt_.std(0),3))
```