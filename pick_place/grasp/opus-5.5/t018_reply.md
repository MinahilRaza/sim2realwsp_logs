HYPOTHESIS: The target gripper's command ramp is ~3x slower. The policy keeps descending only while it senses finger closing velocity, and its lift/carry is triggered by arm and carton-relative state on the training schedule; with slow fingers the descend drive is too weak and lift starts before contact.

The qvel recalibration (fix A, k=3.1) moves the policy in the predicted direction on recorded target closing states. Over the first 12 steps of closing, mean dz becomes 7-10 mm/step more negative and dy 3-8 mm/step smaller; at seed 0, steps 77-78, the descend command rises from -9/+5 to -63/-24 mm/step. But once the recorded arm has started moving up (step 80), the edited policy still carries, because the joint-velocity "momentum" state dominates. The real question is whether the edit prevents the switch from starting at all, which recorded states cannot fully answer. To decide between strengthening this pathway and targeting the lift trigger itself, I'll swap each input group at the recorded switch (target seed 0, t=79/80) back to its t=76 value. That identifies which inputs start the carry.

```python
for (e,t,tb) in [(0,79,76),(0,80,76),(0,80,78)]:
    bd,ba,res=attribution(O_tg,e,t,t-tb)
    print('target seed',tg_seed[e],'t',t,'swap to',tb,'base',bd,'a7',ba)
    for kname,v in res.items(): 
        if abs(v[0])>5 or abs(v[1])>5: print('   ',kname,v)
# pairs of groups
o=O_tg[0,80].copy(); ob=O_tg[0,76]
for combo in [('joint_vel','joint_acc'),('milk_to_eef_pos','milk_to_eef_quat'),('joint_pos','joint_pos_cos','joint_pos_sin','eef_pos','eef_quat','eef_quat_site'),('gripper_qpos','gripper_qvel')]:
    oo=o.copy()
    for g in combo: oo[F[g]]=ob[F[g]]
    d,a7=intent_of(oo[None]); print(combo, d.round(1), a7.round(2))
```