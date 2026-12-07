HYPOTHESIS: the target gripper's position target ramps ~3x more slowly, delaying finger closure and (via wind-up of the ramped target while the fingers are blocked) delaying release ~2-3x, while the policy's arm timing is configuration-driven, so grasps are missed/toppled and releases overshoot (target successes drifted 16 cm during release vs 9 cm in training; failures drift out of the compartment).

Confirmed: in the target the open→place interval is 18.5 steps (vs 9) with 16 cm drift (vs 9.3 cm), and fingers only start opening ~20 steps after the open command (wind-up). The fix I will build is a uniform time dilation of the arm: scale the arm output rows (W2[0:7], b2[0:7]) by s≈0.25 so the sequence runs ~2.3x slower (net-motion ratio 0.38–0.46 across phases), and rescale the velocity-type input columns (joint_vel, joint_acc, gripper_qvel) with bias correction so the network perceives training-scale velocities. Before building it I check that joint velocity is proportional to the action at small |a| (no stiction that would stall a quarter-strength command), since the dilation relies on linearity.

```python
# relation between action and next-step joint velocity, by action magnitude bin (training, free motion assumed)
a_prev = tr['actions'][:,:-1,:7]; v_next = tr['obs'][:,1:,35:42]; v_prev = tr['obs'][:,:-1,35:42]
bins = [(0,0.1),(0.1,0.3),(0.3,0.6),(0.6,0.99),(0.99,1.01)]
for j in [1,3,5]:   # non-dithering joints
    print('joint', j)
    for lo,hi in bins:
        m = (np.abs(a_prev[:,:,j])>=lo)&(np.abs(a_prev[:,:,j])<hi)
        # steady-ish: previous action similar sign & magnitude
        m &= np.abs(tr['actions'][:,:-1,j] - np.roll(tr['actions'][:,:-1,j],1,axis=1))<0.1
        if m.sum()<30: continue
        ratio = (v_next[:,:,j][m]*np.sign(a_prev[:,:,j][m])) / np.maximum(np.abs(a_prev[:,:,j][m]),1e-3)
        print(f'   |a| in [{lo},{hi}): n={m.sum():5d}  median v/a = {np.median(ratio):.3f}   median |v| = {np.median(np.abs(v_next[:,:,j][m])):.3f}')
# dither joints: per-step velocity change vs action change
for j in [0,2,4]:
    da = a_prev[:,1:,j]-a_prev[:,:-1,j]; dv = v_next[:,1:,j]-v_next[:,:-1,j]
    m = np.abs(da)>0.5
    print(f'joint {j}: median dv/da = {np.median(dv[m]/da[m]):.3f}, corr {np.corrcoef(dv[m],da[m])[0,1]:.2f}')
```