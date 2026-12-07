HYPOTHESIS: Lower stiffness and command latency in the target let contact forces during the handle turn deflect the arm's redundant joints (joint 0 up, joint 2 down) far beyond the training range; the policy appears to use arm posture as a proxy for task phase, and the deflected posture resembles the later pulling phase, so it stops driving joint 1 and the handle stalls short of latch release.

The posture is within ~1 sigma of training at the moment of reaching the handle but is already 2.6-3.5 sigma off (joint 0 up, joint 2 down) by the time the handle has turned 0.3 rad, and the deviation is largest in the failing episodes (4 sigma at handle 1.0), so the drift develops under contact during the turn — consistent with a more compliant arm being deflected by the handle reaction forces. To test the "posture read as phase" idea I will (1) check whether the training postures during the pulling phase (hinge > 0.1) resemble the target stall posture, and (2) run counterfactual forward passes on the target stall observations, substituting individual field groups (joint_pos/cos/sin, eef_quat(s), joint_vel, gripper) with values typical of the training turn phase, to see which group restores a[1] ≈ 1; a large effect of the joint_pos/quat groups would confirm the hypothesis.

```python
W = current_weights()
# training postures during pull phase
pull = (O_tr[:, :, 6] > 0.1) & (O_tr[:, :, 6] < 0.3)
print('train pull-phase joint_pos mean', O_tr[pull][:, 14:21].mean(0).round(3), 'sd', O_tr[pull][:, 14:21].std(0).round(3))
print('train pull-phase actions mean', A_tr[pull].mean(0).round(2))
print('target stall posture mean   ', O_tg[m_tg][:, 14:21].mean(0).round(3))
print('train turn posture mean     ', O_tr[m_tr][:, 14:21].mean(0).round(3))
# counterfactual substitution on target stall observations
groups = {
 'joint_pos+cos+sin': list(range(14, 35)), 'joint_pos only': list(range(14, 21)), 'cos+sin only': list(range(21, 35)),
 'eef_quat+site': list(range(52, 60)), 'joint_vel': list(range(35, 42)), 'joint_acc': list(range(42, 49)),
 'gripper': list(range(60, 64)), 'eef_pos': list(range(49, 52)), 'door/handle rel': list(range(7, 13)), 'door/handle abs': list(range(0, 6)),
 'all except handle/hinge': [i for i in range(64) if i not in (6, 13)],
}
Otg_st = O_tg[m_tg]; Otr_ph_raw = O_tr[m_tr]
base = policy_act(W, Otg_st)
print('base target stall actions mean', base.mean(0).round(2))
rng = np.random.default_rng(0)
idx = rng.integers(0, len(Otr_ph_raw), size=len(Otg_st))
for nm, cols in groups.items():
    Oc = Otg_st.copy(); Oc[:, cols] = Otr_ph_raw[idx][:, cols]
    ac = policy_act(W, Oc)
    print(f'{nm:26s} -> actions mean', ac.mean(0).round(2))
```