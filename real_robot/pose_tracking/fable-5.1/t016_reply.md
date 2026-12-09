HYPOTHESIS: the policy drives a 4.6 Hz limit cycle on the real robot; candidate feedback paths that exist only on the robot are (i) body wobble from arm reaction forces entering base_ang_vel/base_lin_vel and hence tip_vel, and (ii) gripper-joint velocity jitter excited by arm vibration — the f1x jitter is now shown to be a consequence of oscillation (std 0.04 in calm rollouts vs 0.25 in oscillating ones), not an independent noise source

The sensitivity analysis shows the arm outputs respond most strongly to tip_vel[2] (0.82 per m/s), wr1 velocity and the f1x velocity channels; on the robot these channels carry 3–6x more step-to-step variation than in training, but for f1x and the arm velocities this is largely the oscillation itself. I now test whether the real body moves with the arm: compute the spectrum of base_ang_vel/base_lin_vel in oscillating target rollouts, their coherence/correlation with arm joint velocity, and the size of the body-motion contribution to tip_vel (lin_vel + ang_vel × tip) compared with the joint contribution (J·qd). Confirmation of (i): base_ang_vel shows a 4.6 Hz peak coherent with the arm, contributing ≥0.05 m/s to tip_vel; refutation: body velocity is flat noise uncorrelated with the arm, which would leave the gripper path and plant dynamics as candidates.

```python
from scipy.signal import periodogram, coherence
e = 1; L = tg['length'][e]; d = logs[e]
o = tg['obs'][e,:L]
ang = o[:,3:6]; lin = o[:,0:3]; tip_b = o[:, OBS_FIELDS['hist5_target_b']] - o[:, OBS_FIELDS['hist5_err5']]/5
tipv = o[:, OBS_FIELDS['hist5_tip_vel']]
body_part = lin + np.cross(ang, tip_b)
joint_part = tipv - body_part
seg = slice(150, L)
print("tip_vel std:", tipv[seg].std(0).round(3), " body contribution std:", body_part[seg].std(0).round(3), " joint contribution std:", joint_part[seg].std(0).round(3))
for k in range(3):
    f,P = periodogram(ang[seg,k]-ang[seg,k].mean(), fs=50); print(f"ang_vel[{k}] peak {f[np.argmax(P)]:.2f} Hz std {ang[seg,k].std():.3f}")
    f,P = periodogram(lin[seg,k]-lin[seg,k].mean(), fs=50); print(f"lin_vel[{k}] peak {f[np.argmax(P)]:.2f} Hz std {lin[seg,k].std():.3f}")
qd5 = o[seg, OBS_FIELDS['hist5_arm_qd']][:,5]
for k in range(3):
    f, C = coherence(ang[seg,k], qd5, fs=50, nperseg=64)
    print(f"coherence ang_vel[{k}] vs wr1 qd at ~4.7 Hz: {C[np.argmin(np.abs(f-4.69))]:.2f}")
# Compare: in training rollout 1 (same goal), body-part std
Lt = tr['length'][1]; o2 = tr['obs'][1,:Lt]
ang2 = o2[:,3:6]; lin2 = o2[:,0:3]; tipb2 = o2[:, OBS_FIELDS['hist5_target_b']] - o2[:, OBS_FIELDS['hist5_err5']]/5
bp2 = lin2 + np.cross(ang2, tipb2)
print("train r1: tip_vel std", o2[150:, OBS_FIELDS['hist5_tip_vel']].std(0).round(3), " body-part std", bp2[150:].std(0).round(3))
# quaternion / position actual motion of body in target during oscillation
quat = np.stack([d[f'quat_wxyz[{j}]'][:L] for j in range(4)],1); pos = np.stack([d[f'position[{j}]'][:L] for j in range(3)],1)
print("body position std during oscillation (m):", pos[seg].std(0).round(4), " quat std:", quat[seg].std(0).round(4))
```