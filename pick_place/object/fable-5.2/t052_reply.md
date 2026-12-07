HYPOTHESIS: The target carton is shorter in the vertical direction only (top about 3.7 cm lower in the world), and the policy's dive-and-close macro runs open-loop in height at a world height tuned to the tall carton, so the fingers close above or at the short carton's top and the grasp fails.

The displacement test rules out the input-level alternative on dynamic grounds too. Moving the hand by 6 cm changes the original policy's commanded descent by under 1 mm per step in both the glide and the dive start, and the small slope has the wrong sign for regulation; the gripper command does not respond either. Candidate A changes the commanded descent by only about 0.5 mm per step, which over an approach would lower the hand by a few millimetres, not the 2 cm needed. So there is no height reference inside the policy to shift, and a height-aware close has to be added; the gate stays the chosen kind of fix. Two details of the gate still need checking. First, in stalled states the original clamp command reaches about +6, which the current gate strength of 6 only just cancels, so I will look at the full range of the raw gripper output to choose a strength that always wins above the top. Second, I want direct evidence that passing the carton top with wider fingers is what protects it. I will tabulate, per target episode, the finger gap as the grip site passes the top level, the minimum gap before contact, and the carton's yaw relative to the closing axis, and check that these separate successes from failures.

```python
allo = np.concatenate([tr['obs'].reshape(-1,64), tg['obs'].reshape(-1,64)]).astype(np.float64)
ro_all = raw_out(Worig, allo)[:,7]
print('raw gripper output (original, all recorded obs): quantiles 50,90,99,99.9,max:', np.round(np.quantile(ro_all,[.5,.9,.99,.999,1.0]),2), '| min', ro_all.min().round(2))
# same with open-finger readings (what the gate would have to beat while it holds the fingers open)
ro_open = raw_out(Worig, open_fingers(allo))[:,7]
print('raw gripper output with open-finger readings: quantiles 50,90,99,99.9,max:', np.round(np.quantile(ro_open,[.5,.9,.99,.999,1.0]),2))
def yaw_of(q):  # rotation about world z of the carton x-axis
    R = quat_to_R(q); return np.degrees(np.arctan2(R[...,1,0], R[...,0,0]))
rows=[]
for e,s in enumerate(seeds):
    obs = tg['obs'][e].astype(np.float64); fm = first_move(tg, e)
    h = obs[:,51]-obs[:,9]; gap = obs[:,60]-obs[:,61]
    pre = np.arange(500) < fm
    def gap_at(level):
        idx = np.where(pre & (h<=level))[0]
        return gap[idx[0]] if len(idx) else np.nan
    Re_ = quat_to_R(obs[fm-1,52:56]); yax = Re_[:,1]; gy = np.degrees(np.arctan2(yax[1], yax[0]))
    rel_yaw = (gy - yaw_of(obs[fm-1,10:14])) % 90.0; rel_yaw = min(rel_yaw, 90-rel_yaw)
    k0 = np.where(pre & (np.arange(500)>20) & (gap<0.079))[0]
    rows.append((s, bool(tg['success'][e]), fm, h[fm-1], gap[fm-1], gap_at(0.065), gap_at(0.058), gap_at(0.050), gap[20:fm].min(), rel_yaw, obs[fm-1,1], np.degrees(np.arccos(np.clip(-Re_[2,2],-1,1)))))
dg = pd.DataFrame(rows, columns=['seed','succ','first_move','h_fm','gap_fm','gap@h.065','gap@h.058','gap@h.050','min_gap_pre','yaw_off_deg','rel_y','hand_tilt_deg'])
print(dg.sort_values('succ').round(3).to_string())
print(dg.groupby('succ')[['h_fm','gap@h.058','gap@h.050','min_gap_pre','yaw_off_deg','hand_tilt_deg']].mean().round(3))
```