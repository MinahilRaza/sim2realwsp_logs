HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing that ends only near/at the bar, so with the raised rim the fingertips reach rim level ~12 steps earlier than in training, before the (joint-speed-limited) lateral servo has moved the gripper over the bar, and the arm wedges on the loop/rim.

The ramp edit fixes the geometry in the training env (median inward offset at the rim crossing 16 → 4 mm) but barely helps in the target (47 → 41 mm) because perceiving the handle further out also speeds the descent and the lateral joints are already speed-limited: the real bottleneck is the time the open-loop descent gives the lateral servo (~12 steps in the target vs ~22 in training). I therefore need to know what ends the swing, i.e. which observation group drives the pre-clip shoulder output from ≈+3.5 (t≈10) to ≈0 (t≈30-35): I will swap observation groups between the saturated and the decayed instants of the same training episode (own joint positions, own velocities/accelerations, own eef pose, own g2h, fingers, the other arm, pot) and read the pre-clip shoulder output. If one group (e.g. own joint positions) carries the decay, a perception shift on that group can end the swing earlier/higher in the target; if it is g2h (lateral proximity), the policy descends until laterally aligned and the slow-descent route is the only option.

```python
groups = {
 'own_jpos': list(F['robot0_joint_pos'])+list(range(F['robot0_joint_pos_cos'].start,F['robot0_joint_pos_sin'].stop)),
 'own_vel_acc': list(range(F['robot0_joint_vel'].start,F['robot0_joint_acc'].stop)),
 'own_eef': list(range(F['robot0_eef_pos'].start,F['robot0_eef_quat_site'].stop)),
 'own_g2h': [13,14,15], 'own_fingers': list(range(65,69)),
 'other_arm_all': list(range(69,119))+[16,17,18], 'pot': list(range(0,13)),
}
groups['own_jpos']=list(range(19,26))+list(range(26,40))
rows=[]
for e in [0,3,9,12,5,7]:
    out=pre_out(O_tr[e]); t_sat=10
    # decay time: first t>15 where out1<0.5
    tt=np.where(out[16:,1]<0.5)[0]; t_dec=16+tt[0]
    o_s=O_tr[e,t_sat].astype(np.float64); o_d=O_tr[e,t_dec].astype(np.float64)
    line=f'ep {e}: out1 at t={t_sat}: {out[t_sat,1]:+.2f}, at t={t_dec}: {out[t_dec,1]:+.2f} | swap into sat obs: '
    for g,ids in groups.items():
        o2=o_s.copy(); o2[ids]=o_d[ids]; line+=f'{g}:{pre_out(o2[None])[0,1]:+.2f} '
    line+='| swap into decayed obs (from sat): '
    for g,ids in groups.items():
        o2=o_d.copy(); o2[ids]=o_s[ids]; line+=f'{g}:{pre_out(o2[None])[0,1]:+.2f} '
    print(line)
```