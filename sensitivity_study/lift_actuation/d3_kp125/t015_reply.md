HYPOTHESIS: A 3-step (150 ms) action delay plus a 1.22 times stronger arm response destabilise the policy's feedback loop, and the arm oscillation leaks into a7, whose own command is also late. The cube is then lost while lifted because a7 turns negative.

The hold window of seed 6 confirms this. After lifting to z = 0.869 at steps 107-127, a7 drifts from about 1 down to 0.15, -0.15 and -0.98, the gripper opens from 0.040 to 0.072, and the cube falls. In training the a7 while lifted averages 0.55 (17% negative); in target successes it is 0.45 (23% negative), in failures only 0.11 (41% negative). So the grasp is lost because a7 is dragged negative, while the arm oscillates. I will now separate which input groups pull a7 down at those moments. A counterfactual low-pass on the fast groups (joint velocity and acceleration, gripper velocity) and on the slow groups, applied to the recorded lifted states in the target, shows which group's variation lowers a7, compared with the same test in training.

```python
def lowpass(x,n=9):
    k=np.ones(n)/n; pad=np.pad(x,((n//2,n//2),(0,0)),mode='edge'); return np.stack([np.convolve(pad[:,i],k,mode='valid') for i in range(x.shape[1])],1)
groups={'joint_vel':[(31,38)],'joint_acc':[(38,45)],'gripper_qvel':[(58,60)],'gripper_qpos':[(56,58)],'gtc+eef':[(7,10),(45,48)],'joint_pos+trig':[(10,31)],'vel+acc':[(31,45)],'eef_quat':[(48,56)]}
def test(d,eps,tmask_fn,label):
    for gn,gl in groups.items():
        da=[];flips=[];base7=[]
        for e in eps:
            o=d['obs'][e]; m=tmask_fn(d,e)
            if m.sum()<20: continue
            X=lowpass(o.copy(),9)
            Z=o.copy()
            for a_,b_ in gl: Z[:,a_:b_]=X[:,a_:b_]
            b=policy_act(P,o)[:,7]; c=policy_act(P,Z)[:,7]
            da.append(np.abs(c-b)[m].mean()); flips.append((np.sign(c)!=np.sign(b))[m].mean()); base7.append(b[m].mean())
        print(label,gn,'mean|da7|',round(float(np.mean(da)),3),'sign flips',round(float(np.mean(flips)),3))
lifted=lambda d,e: d['is_success'][e].astype(bool)
test(tg,[e for e in range(20)],lifted,'TARGET lifted')
test(tr,idx,lifted,'TRAIN lifted')
# a7 K on hold states: finite difference wrt gripper qpos/qvel/joint_vel in target lifted states
Rl=np.concatenate([tg['obs'][e][lifted(tg,e)] for e in range(20)])[::7]
for nm,ix in (('gripper_qpos',56),('gripper_qvel',58),('eefz',47),('gtc_z',9),('joint_vel1',32),('joint_vel3',34)):
    Z=Rl.copy();h=np.abs(Rl[:,ix]).std()*0.1+1e-3; Z[:,ix]+=h; print('d a7/d',nm,round(float(((policy_act(P,Z)-policy_act(P,Rl))[:,7]/h).mean()),2))
```