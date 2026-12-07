HYPOTHESIS: the weak target gripper cannot complete the finger-1 opening at the handle; in training the hand simultaneously advances (+x, 1.5 cm) and the finger opens, while in the target the hand stalls—so the policy's advance command may depend on inputs that differ in the wedge (finger opening, hx, handle angle), creating a deadlock the policy never breaks

Field-swap attribution at matched times (t=55–65, before the arm configurations diverge much) will show which observation differences make the policy stop advancing in the target: I will replace, one group at a time, the target observation fields with the training twin's values and measure the joint-1/2 commands (train ≈0.8–0.9, target ≈0.3). If the finger inputs (or hx/hy) carry the effect, a targeted edit that makes the policy keep advancing when finger 1 is partially open (its advance should not wait on the door-side finger) could resolve the deadlock; if it is the arm configuration, the deadlock is mechanical and a different fix is needed.

```python
e=5; o1=tr['obs'][e]; o2=tg['obs'][e]
groups={'door/handle pos (0-6)':slice(0,7),'offsets (7-13)':slice(7,13),'handle_qpos':slice(13,14),'joint_pos+cos+sin':slice(14,35),'joint_vel+acc':slice(35,49),'eef_pos':slice(49,52),'eef_quat(s)':slice(52,60),'gripper qpos':slice(60,62),'gripper qvel':slice(62,64)}
for t in [55,60,65]:
    base=o2[t].copy(); a_t=policy_act(W,base[None])[0]; a_tr=policy_act(W,o1[t][None])[0]
    print(f'--- t={t}: target act {np.round(a_t[:7],2)} | train act {np.round(a_tr[:7],2)}')
    for g,s in groups.items():
        oo=base.copy(); oo[s]=o1[t,s]; aa=policy_act(W,oo[None])[0]
        print(f'   swap {g:22s}: {np.round(aa[:7],2)}')
    # all except joints
    oo=base.copy(); 
    for s in [slice(0,14),slice(49,64)]: oo[s]=o1[t,s]
    print('   swap all but joint pos/vel/acc:', np.round(policy_act(W,oo[None])[0][:7],2))
```