HYPOTHESIS: the main failure mode in both environments is an absorbing "closed on nothing" state, with the cube 4–5 cm below the gripper, fingers closed, a7 stuck at +0.5 to +1 and the arm frozen. The finger positions do gate the arm: |arm action| rises from 0.01 to 0.5+ as the fingers open. But a7 stays at about +1 even when I open the fingers, so the finger inputs alone are not what holds the gripper closed. Something else in this out-of-distribution state keeps a7 high, probably the all-zero joint_vel and joint_acc of a frozen arm, or the cube pose.

To find the input group that holds a7 high, I'll ablate each input group in the stuck states (set its normalised value to 0 = the training mean) and also swap in typical approach-phase values for the dynamic channels. I'll watch a7 and the arm activity.

```python
groups = ['cube_pos','cube_quat','gripper_to_cube_pos','joint_pos','joint_pos_cos','joint_pos_sin','joint_vel','joint_acc','eef_pos','eef_quat','eef_quat_site','gripper_qpos','gripper_qvel']
cases = [('tg',15,325),('tr',22,413),('tr',57,348),('tr',65,346),('tr',89,409)]
print('baseline a7 / arm|a|:')
res={}
for nm_,e,t in cases:
    O = TG_O if nm_=='tg' else TR_O
    x = normalize(O[e,t]).copy()
    a=act_x(x[None])[0][0]; res[(nm_,e)]=[('base',a[7],np.abs(a[:7]).mean())]
    for g in groups:
        x2=x.copy(); x2[OBS_FIELDS[g]]=0.0
        a=act_x(x2[None])[0][0]; res[(nm_,e)].append((g,a[7],np.abs(a[:7]).mean()))
for k,v in res.items():
    print(k, ' | '.join(f"{g}:{a7:+.2f}/{aa:.2f}" for g,a7,aa in v))
# the stuck states in normalized units: which inputs are far from 0?
for nm_,e,t in cases[:3]:
    O = TG_O if nm_=='tg' else TR_O
    x = normalize(O[e,t]); big = np.argsort(-np.abs(x))[:10]
    print(nm_,e,[ (nm(i), round(float(x[i]),1)) for i in big])
# typical approach-phase value of joint_vel/acc at similar g2c (gz<-4cm, d<7cm) in train
m = (TR_O[:,40:100,9]<-0.04)&(TR_O[:,40:100,9]>-0.06)
ap = TR_O[:,40:100][m]
print('approach states n', len(ap), ' mean |jvel|', np.abs(ap[:,31:38]).mean().round(3), ' mean|jacc|', np.abs(ap[:,38:45]).mean().round(3), ' a7 there:', TR_A[:,40:100,7][m].mean().round(2))
st = np.array([TG_O[15,325],TR_O[22,413],TR_O[57,348]])
print('stuck mean |jvel|', np.abs(st[:,31:38]).mean().round(4), ' |jacc|', np.abs(st[:,38:45]).mean().round(4))
```