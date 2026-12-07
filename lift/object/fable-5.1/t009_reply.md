HYPOTHESIS: the target cube is ~20% larger; the policy's lift set point is lower in the target (held cube hovers at 0.850 m on average vs 0.863 m in training, with eps 10 and 15 sagging below 0.84 m), most plausibly because the wider finger spacing while holding (gripper_qpos opening 4.9-7.0 cm vs ≈4.1 cm) shifts the network toward its "not yet grasped / keep descending" behaviour; a secondary mode is finger-on-top collision during the offset descent (ep 2).

The hover statistics confirm a systematic lowering: training successes hover the cube at 0.863 m (eef 0.864 m, finger opening 4.1 cm), target held episodes at 0.850 m (eef 0.854 m, opening 4.9-7.0 cm), and eps 10 and 15 drift down to 0.839 m with the cube still firmly held (held=1.00) — a 1.3 cm lower set point with only ~1 cm margin makes failures a matter of chance. Within training the (few) wide-opening grasps also hover lower, consistent with a gripper_qpos effect, but I need causal evidence. I will estimate the eef-velocity Jacobian from the training data (regression of Δeef on Δjoint_pos, a data model only) to translate joint actions into a vertical action component, then run counterfactual forward passes on the target hover observations: replace the gripper_qpos (and separately cube_pos z, dz, eef z) with training-typical values and measure how the vertical action component changes. If substituting training-like finger spacing turns the hover action into a net upward command while the other substitutions do not, the gripper_qpos pathway is the cause.

```python
W = current_weights()
# Jacobian estimate from training data: d eef_pos ~ J d joint_pos
dq = (otr[:,1:,10:17]-otr[:,:-1,10:17]).reshape(-1,7)
de = (otr[:,1:,45:48]-otr[:,:-1,45:48]).reshape(-1,3)
mask = np.abs(dq).sum(1) > 1e-4
J, *_ = np.linalg.lstsq(dq[mask], de[mask], rcond=None)   # (7,3)
J = J.T
print('J (3x7):\n', J.round(3))
pred = dq[mask] @ J.T
print('R2 per axis:', 1 - ((de[mask]-pred)**2).sum(0)/((de[mask]-de[mask].mean(0))**2).sum(0))
# how does action relate to subsequent dq? (tracking factor)
a_flat = atr[:,:-1,:7].reshape(-1,7)[mask]
k = (a_flat*dq[mask]).sum(0)/(a_flat**2).sum(0)
print('per-joint dq per unit action:', k.round(4))
def vz(actions):  # vertical eef velocity proxy per step from action (m/step), using mean tracking factor
    return (actions[...,:7] * k) @ J[2]
# baseline vz during hover: training vs target
print('train hover vz mean (succ, last 100):', vz(atr[succ_tr,-100:,:]).mean())
print('target hover vz mean (held eps, last 100):', vz(atg[htg.cubez.values>0.835,-100:,:]).mean())
print('target ep10 last100 vz:', vz(atg[10,-100:,:]).mean(), ' ep15:', vz(atg[15,-100:,:]).mean())
```