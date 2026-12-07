HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing that ends only near/at the bar, so with the raised rim the fingertips reach rim level ~12 steps earlier than in training, before the speed-limited lateral servo has moved the gripper over the bar, and the arm wedges on the loop/rim.

Same analysis as planned (a slice-iteration bug only): swap observation groups between the saturated (t=10) and decayed (first t>15 with pre-clip shoulder output < 0.5) instants of the same training episode to find which input group ends the swing.

```python
def rng_(sl): return list(range(sl.start, sl.stop))
groups = {
 'own_jpos': rng_(F['robot0_joint_pos'])+rng_(F['robot0_joint_pos_cos'])+rng_(F['robot0_joint_pos_sin']),
 'own_vel_acc': rng_(F['robot0_joint_vel'])+rng_(F['robot0_joint_acc']),
 'own_eef': rng_(F['robot0_eef_pos'])+rng_(F['robot0_eef_quat'])+rng_(F['robot0_eef_quat_site']),
 'own_g2h': [13,14,15], 'own_fingers': list(range(65,69)),
 'other_arm': list(range(69,119))+[16,17,18], 'pot': list(range(0,13)),
}
for e in [0,3,9,12,5,7]:
    out=pre_out(O_tr[e]); t_sat=10
    tt=np.where(out[16:,1]<0.5)[0]; t_dec=16+tt[0]
    o_s=O_tr[e,t_sat].astype(np.float64); o_d=O_tr[e,t_dec].astype(np.float64)
    line=f'ep {e}: out1 t={t_sat}: {out[t_sat,1]:+.2f}, t={t_dec}: {out[t_dec,1]:+.2f} | into sat: '
    for g,ids in groups.items():
        o2=o_s.copy(); o2[ids]=o_d[ids]; line+=f'{g}:{pre_out(o2[None])[0,1]:+.2f} '
    line+='| into decayed: '
    for g,ids in groups.items():
        o2=o_d.copy(); o2[ids]=o_s[ids]; line+=f'{g}:{pre_out(o2[None])[0,1]:+.2f} '
    print(line)
```