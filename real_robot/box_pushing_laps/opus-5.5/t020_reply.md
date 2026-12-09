HYPOTHESIS: The robot cannot bring its forearm into contact with the box the way it did in training: sh1 is capped near 0.3 rad and possibly the body pose is not applied (pose targets are always 0 on the robot). The forearm therefore stays about 0.2-0.3 m short of the box face (near=0 most of the time). The policy then moves the box only in brief, saturated yaw sweeps with the arm extended, repeatedly overshooting and walking around the box. The ±0.15 velocity clip and extra latency add to this.

The trace of target rollout 8's settle phase shows the robot at 1.1-1.3 m from the box centre with the forearm point about 0.5 m short of the box centre and near=0 almost all the time. The box moves only in brief sweeps: wz raw ≈ +6, with sh0 = +1 and el0 = -1 extending the arm, then el0 = +1, a strafe vy ≈ -6 back to reposition, and repeat. The sweeps knock the box 3-25 cm and 10-40 deg at a time, so it never settles within 0.08 m. Training rollouts while the box moves have the robot closer (median 0.97 m) with the forearm near the box 75% of the time. Next I'll check whether body pose differs: projected gravity (pitch/roll) from the observation in both environments, base height in the target vs the nominal, and the sdk_sent_pose / body_override columns. A pitched-forward body in training that is level on the robot would mean a second arm-reach difference beyond sh1.

```python
pg_tr=np.concatenate([T['obs'][e,:int(T['length'][e]),6:9] for e in range(100)])
pg_tg=np.concatenate([G['obs'][k,:len(P[k]),6:9] for k in range(16)])
print('proj grav train pct10/50/90\n',np.round(np.percentile(pg_tr,[10,50,90],0),3))
print('proj grav target pct10/50/90\n',np.round(np.percentile(pg_tg,[10,50,90],0),3))
bh=np.concatenate([c.base_height.to_numpy() for c in C]); print('target base height pct',np.round(np.percentile(bh,[10,50,90]),3))
for nm in ['body_override[0]','body_override[1]','body_override[2]','sdk_sent_pose[0]','sdk_sent_pose[1]','sdk_sent_pose[2]','sdk_sent_height_offset','wrapper_out.pose_smoothed[0]']:
    v=np.concatenate([c[nm].to_numpy() for c in C]); print(nm, np.round(np.nanpercentile(v,[1,50,99]),3))
print('train mid_out 3-5 pct', np.round(np.percentile(mo[:,3:6],[1,50,99],0),3))
```