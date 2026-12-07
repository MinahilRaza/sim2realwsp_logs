HYPOTHESIS: The target corrupts only the cube-position observation (cube_pos and gripper_to_cube_pos) with a constant bias (+0.0100, 0, 0) m plus white noise (σ ≈ 3 mm). The bias mis-centres grasps, which is the primary failure cause. Fix A removes the bias inside b0.

The local-Jacobian check in run 15 showed that, at recorded target states where the gripper was off-centre (true g2c_x < −1.5 cm, n = 150), Fix A cuts the commanded +x eef displacement from +4.9 to +1.4 mm per step. Across the other x-bins it shifts commands by −1.2 to −3.6 mm per step, the expected direction (re-centring toward the true cube). It also raises a7 slightly for well-aligned states (0.20 → 0.30), consistent with the policy now "seeing" alignment where it really is. Before investing in further edits, I want to rule out any other corruption in the target observations. Specifically I'll check:
- cube_quat during rest;
- internal consistency of joint_pos_cos/sin with joint_pos;
- joint_vel against finite differences of joint_pos;
- gripper_qvel against finger-position differences;
- eef_quat between environments at matched early steps.

All residuals equal between environments would confirm the cube-position channels are the only difference; a mismatch would reveal a second cause.

```python
for name,o in [('train',tr['obs']),('target',tg['obs'])]:
    c1 = np.abs(o[:,:,17:24]-np.cos(o[:,:,10:17])).max(); s1=np.abs(o[:,:,24:31]-np.sin(o[:,:,10:17])).max()
    v_fd = (o[:,1:,10:17]-o[:,:-1,10:17])*20; vres = np.abs(v_fd - 0.5*(o[:,1:,31:38]+o[:,:-1,31:38]))
    gv_fd = (o[:,1:,56:58]-o[:,:-1,56:58])*20; gres=np.abs(gv_fd-0.5*(o[:,1:,58:60]+o[:,:-1,58:60]))
    qn = np.abs(np.linalg.norm(o[:,:,3:7],axis=2)-1).max()
    print(f'{name}: cos err {c1:.2e} sin err {s1:.2e} | jointvel vs fd median {np.median(vres):.4f} p99 {np.percentile(vres,99):.4f} | grip vel vs fd median {np.median(gres):.4f} | quat norm err {qn:.1e}')
# cube_quat during rest, target vs train
print('cube_quat rest diff max', np.abs(o_tg[:,5:70,3:7]-o_tr[:,5:70,3:7]).max())
# arm obs at matched steps 0..30 (actions nearly same early on) : eef_quat, joint_pos diff growth
for t in [0,1,5,10,20]:
    print('t',t,'max |joint_pos diff|', np.abs(o_tg[:,t,jp]-o_tr[:,t,jp]).max().round(5), ' eef diff', np.abs(o_tg[:,t,eef]-o_tr[:,t,eef]).max().round(5), ' gq diff', np.abs(o_tg[:,t,56:58]-o_tr[:,t,56:58]).max().round(5))
```