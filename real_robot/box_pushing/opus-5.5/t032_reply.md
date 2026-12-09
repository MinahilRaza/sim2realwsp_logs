HYPOTHESIS: The main target difference is the ±0.15 per-component velocity cap, which distorts the direction of the commanded motion, plus a longer base lag. With Fix A (+B) the target becomes, for the policy, a time-scaled copy of training: the effective lags in training-equivalent time are vx 0.145 s (training 0.12), vy 0.25 s (training 0.14) and wz 0.095 s (training 0.105), so only the lateral lag stays elevated.

The noise check supports adding the velocity-input rescaling (Fix B). Target velocity noise ×2 (0.042/0.035/0.106) matches training noise (0.029/0.033/0.106), and the effect on actions is small (mean |Δa| ≤ 0.02), so B makes the inputs consistent without amplifying noise beyond what the policy was trained with. Before refining further, I want direct evidence from the recorded rollouts that the cap's distortion changes the policy's manoeuvres. Target and training rollouts start from the same poses, so their first approach to the box is comparable. I will compare the robot's path up to the first near_box contact: the contact location in the box frame (which face, where) and the robot heading at contact, for target vs training. If target first contacts land on different faces or at different positions for many starts, the distortion visibly changes the policy's plan. If they match and just take longer, the approach phase is fine and the damage happens later.

```python
rows=[]
for k in range(16):
    i_tr=int(tr['phase_first_step'][k,0]); i_tg=int(tg['phase_first_step'][k,0])
    o_tr=tr['obs'][k,max(i_tr,0)]; o_tg=tg['obs'][k,max(i_tg,0)]
    # robot pose in box frame (training: box_pose & robot_pose in box-start frame)
    bp=tr['box_pose'][k,i_tr]; rp=tr['robot_pose'][k,i_tr]
    d=rp[:2]-bp[:2]; c,s=np.cos(bp[2]),np.sin(bp[2]); r_tr=(c*d[0]+s*d[1], -s*d[0]+c*d[1], np.rad2deg(np.angle(np.exp(1j*(rp[2]-bp[2])))))
    p=P[k]; bpt=np.array([p['box_pos[0]'][i_tg],p['box_pos[1]'][i_tg],p['box_yaw'][i_tg]]); rpt=np.array([p['robot_pos[0]'][i_tg],p['robot_pos[1]'][i_tg],p['robot_yaw'][i_tg]])
    d=rpt[:2]-bpt[:2]; c,s=np.cos(bpt[2]),np.sin(bpt[2]); r_tg=(c*d[0]+s*d[1], -s*d[0]+c*d[1], np.rad2deg(np.angle(np.exp(1j*(rpt[2]-bpt[2])))))
    # start pose in box frame (target)
    rows.append(dict(k=k, t_tr=i_tr*0.02, t_tg=round(p['t'][i_tg]-p['t'][0],2), rel_tr=np.round(r_tr,2).tolist(), rel_tg=np.round(r_tg,2).tolist(),
                     box_moved_tr=np.round(np.hypot(*(bp[:2])),2), box_moved_tg=np.round(np.hypot(*(p['box_disp_xy[0]'][i_tg],p['box_disp_xy[1]'][i_tg])),2)))
print(pd.DataFrame(rows).to_string())
```