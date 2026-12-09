HYPOTHESIS: The main cause is the target controller's ±0.15 velocity cap together with the real Spot's slower response. In addition, the target's observation of the forearm point relative to the box may be biased by a few cm, for example through an offset between the mocap robot body origin and the true base frame. Under identical selection criteria, the forearm point reads 3-6 cm closer to the box surface during target pushes on all four faces (median 0.060 vs 0.097 m).

The fair comparison (near_box & box moving, upright box) confirms a systematic gap. It is about equal on all four faces (+x 0.064 vs 0.093, -x 0.060 vs 0.098, +y 0.062 vs 0.102, -y 0.042 vs 0.098), so it is not a box-centre offset, which would make opposite faces differ in opposite directions. It could be a different contact geometry, or a constant offset in how the target computes the forearm point in the robot frame, such as a mocap body-origin offset. I will test this directly at step 0 of every rollout, where the arm is in the push pose (arm_q_rel ≈ 0) and the body is level in both environments. There, the forearm point in the base frame, ee_to_box plus the box centre expressed in the base frame from the pose data, must be the same kinematic point in both environments. If the target's step-0 forearm point differs from training by a consistent vector, the target observation carries an offset that an input-bias correction can remove. If they agree within about 1 cm, the observation is unbiased and the closer contact is a real geometric difference.

```python
def f_base_target(k, i):
    p=P[k]; o=arr(p,'obs',46)[i]
    d=np.array([p['box_pos[0]'][i]-p['robot_pos[0]'][i], p['box_pos[1]'][i]-p['robot_pos[1]'][i], p['box_pos[2]'][i]-p['robot_pos[2]'][i]])
    q=np.array([p['robot_quat_xyzw[%d]'%j][i] for j in range(4)])[None]; R=q2R(q)[0]
    return o[19:22] + R.T@d, o[9:14]
def f_base_train(k,i):
    o=tr['obs'][k,i]; bp=tr['box_pose'][k,i]; rp=tr['robot_pose'][k,i]
    d=bp[:2]-rp[:2]; c,s=np.cos(rp[2]),np.sin(rp[2])
    return np.r_[o[19:21]+np.array([c*d[0]+s*d[1], -s*d[0]+c*d[1]]), np.nan], o[9:14]
ft=np.array([f_base_target(k,0)[0] for k in range(16)]); qt=np.array([f_base_target(k,0)[1] for k in range(16)])
fr=np.array([f_base_train(k,0)[0] for k in range(100)]); qr=np.array([f_base_train(k,0)[1] for k in range(100)])
print('step0 arm_q_rel max abs: target', np.abs(qt).max().round(3), ' train', np.abs(qr).max().round(3))
print('forearm point in base frame at step 0: target mean', ft.mean(0).round(3), 'std', ft.std(0).round(3))
print('                                        train  mean', fr.mean(0).round(3), 'std', fr.std(0).round(3))
# also z: ee_to_box z at step0 and box centre height relative to base
print('target ee_to_box z at step0', np.array([tg['obs'][k,0,21] for k in range(16)]).mean().round(3), ' train', tr['obs'][:,0,21].mean().round(3))
print('target robot z (mocap) at step 0', np.array([P[k]['robot_pos[2]'][0] for k in range(16)]).round(3), ' base_height (robot)', np.array([C[k]['base_height'][0] for k in range(16)]).round(3))
```