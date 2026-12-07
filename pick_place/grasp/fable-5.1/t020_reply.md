HYPOTHESIS: the target gripper's position target ramps ~3x more slowly, delaying finger closure and (via wind-up of the ramped target while the fingers are blocked) delaying release ~2-3x, while the policy's arm timing is configuration-driven, so grasps are missed/toppled and releases overshoot the compartment.

Joint velocity is proportional to the action across magnitudes (v/a ≈ 0.12–0.16, no stiction), so a quarter-strength command gives a proportionally slower arm. I now build the time-dilation edit: arm output rows scaled by s=0.25 (expected net slowdown ≈2.3x given saturation), and the velocity-type input columns (joint_vel, joint_acc ×2.4 = 1/expected arm ratio; gripper_qvel ×3 = inverse finger-speed ratio) rescaled with the exact bias correction for the normalisation means, so the network perceives training-scale velocities. Offline check: on training observations whose velocity fields are dilated by the realistic per-joint/per-phase ratios, the edited policy should reproduce the original gripper command and the sign of every arm action far better than the uncompensated version; I report these numbers for both variants before saving.

```python
W0o, b0o, W1o, b1o, W2o, b2o = [load_original(n) for n in ['W0','b0','W1','b1','W2','b2']]
mean = NORM['obs_mean']; std = np.sqrt(NORM['obs_var'] + NORM['epsilon'])
def build(s, c_joint, c_grip):
    W0n = W0o.copy(); b0n = b0o.copy()
    cols_j = list(range(35,49)); cols_g = [62,63]
    for cols, c in [(cols_j, c_joint), (cols_g, c_grip)]:
        for col in cols:
            b0n += W0o[:,col] * mean[col] * (c-1) / std[col]
            W0n[:,col] = W0o[:,col] * c
    W2n = W2o.copy(); b2n = b2o.copy()
    W2n[:7] *= s; b2n[:7] *= s
    return {'W0':W0n,'b0':b0n,'W1':W1o,'b1':b1o,'W2':W2n,'b2':b2n}
s=0.25
Wc = build(s, 2.4, 3.0)      # compensated
Wu = build(s, 1.0, 1.0)      # uncompensated dilation
# realistic dilated observations from training: per joint ratio drawn from the closing/liftcarry tables (s=0.25)
ratios = np.array([0.40, 0.51, 0.37, 0.42, 0.50, 0.50, 0.73])  # approx per-joint net-motion ratios at s=0.25
obs_f = tr['obs'].reshape(-1,64)
obs_d = obs_f.copy()
obs_d[:,35:42] *= ratios; obs_d[:,42:49] *= ratios; obs_d[:,62:64] /= 3.0
a_orig = policy_act(W, obs_f)
for name, Wx in [('compensated', Wc), ('uncompensated', Wu)]:
    a_new = policy_act(Wx, obs_d)
    arm_sign = (np.sign(a_new[:,:7]) == np.sign(a_orig[:,:7])) | (np.abs(a_orig[:,:7])<0.05)
    grip_diff = np.abs(a_new[:,7]-a_orig[:,7])
    grip_flip = (np.sign(a_new[:,7]) != np.sign(a_orig[:,7])) & (np.abs(a_orig[:,7])>0.3)
    print(f'{name:14s}: arm sign agreement {arm_sign.mean():.3f}; gripper mean|diff| {grip_diff.mean():.3f}; gripper sign flips (|orig|>0.3) {grip_flip.mean():.3f}')
    # ratio of new arm action to s*orig where unsaturated
    m = np.abs(out.reshape(-1,8)[:,:7])<1
    print(f'                 median new/orig arm action (unsaturated orig): {np.median((a_new[:,:7][m])/(np.where(np.abs(a_orig[:,:7][m])>0.02,a_orig[:,:7][m],np.nan))):.3f}')
# sanity: exact compensation case (ratios all 1/2.4, finger 1/3) must reproduce the original gripper command exactly
obs_e = obs_f.copy(); obs_e[:,35:49] /= 2.4; obs_e[:,62:64] /= 3.0
a_e = policy_act(Wc, obs_e)
print('exact-dilation reproduction: max |gripper diff|', np.abs(a_e[:,7]-a_orig[:,7]).max().round(5), ' max |arm_new - clip(s*pre)|', np.abs(a_e[:,:7]-np.clip(s*out.reshape(-1,8)[:,:7],-1,1)).max().round(5))
```