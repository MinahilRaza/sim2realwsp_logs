HYPOTHESIS: The carton is about 3.6 cm shorter. The policy's close onset is not driven by the hand's height (perceiving it 3.6–7 cm higher even raises the close drive slightly, by about 0.1), so it starts closing at the same approach state as in training (eef_z about 0.96) and the fingers reach carton width about 3.6 cm too high.

The perception remap (fix A) does not delay close onset; it slightly advances it. So it will not repair the grasp, and I will drop it as the primary fix. Before onset, the grip pre-activation climbs from about −0.35 to +0.7 over the last 3–4 steps in both environments, so some state feature crosses a threshold. I will find it with a swap attribution between the frame 8 steps before onset and the frame 1 step before onset (fingers still open). I will do this over all training and target episodes, averaging the contribution of each input group, and also of the individual dimensions inside the top groups. If one feature, for example a specific joint velocity component or the horizontal alignment in milk_to_eef x/y, explains most of the rise, then the close trigger is "the hand has finished aligning horizontally". The right fix would then postpone the close relative to that trigger, or speed up the descent so the hand is lower when it fires.

```python
def swap_group_attr(Fl, Fe):
    base=pre_grip(Fl); res={}
    for k,s in groups.items():
        o=Fl.copy(); o[:,s]=Fe[:,s]; res[k]=(pre_grip(o)-base)
    return base,res
for name,D,on in [('TRAIN',tr,on_tr),('TARGET',tg,on_tg)]:
    O=D['obs']; Fl=[];Fe=[]
    for i in range(O.shape[0]):
        t=on[i,0]
        if np.isnan(t) or t<25: continue
        t=int(t); Fl.append(O[i,t-1]); Fe.append(O[i,t-8])
    Fl=np.array(Fl);Fe=np.array(Fe)
    base,res=swap_group_attr(Fl,Fe)
    print(name,'n',len(Fl),'grip pre late',base.mean().round(2),'early',pre_grip(Fe).mean().round(2))
    print('  mean change when group reverted to early value:',{k:round(v.mean(),2) for k,v in res.items()})
    # per-dimension for joint_vel, milk_to_eef_pos, joint_acc
    for k in ['joint_vel','joint_acc','milk_to_eef_pos','eef_pos','gripper_qvel']:
        s=groups[k]; d=[]
        for j in range(s.start,s.stop):
            o=Fl.copy(); o[:,j]=Fe[:,j]; d.append((pre_grip(o)-base).mean())
        print('   ',k,np.round(d,2), ' late-early mean value', np.round((Fl[:,s]-Fe[:,s]).mean(0),3))
```