HYPOTHESIS: In both environments the policy triggers the gripper close mainly from a change in arm velocity/acceleration (a deceleration cue), not from geometry. In the target, the 2-step-delayed, 0.7×-weaker plant produces that cue early (decelerations from the delayed-loop ringing or the slower approach) while the gripper is still about 1.9 cm above the cube centre.

Run 56 shows the a7 jump at close onset (+0.40 target, +0.51 training, over about 2 steps) is carried by joint_vel (+0.21 / +0.20) and joint_acc (+0.09 / +0.29). Geometry inputs contribute only 0.01–0.03. So the close decision is learned as a dynamic cue in both environments, and the question is why the cue fires higher above the cube in target. I'll align all episodes at close onset and average eef vertical and lateral velocity, eef–cube height offset and a7 from 15 steps before to 8 after. I'll also map the gripper output's joint-velocity sensitivity into eef-velocity space using the kinematic Jacobian, to see what motion the cue reads (e.g. "downward speed drops"). If in target the descent velocity shows a dip at onset at a higher position (ringing-induced deceleration), damping the ringing is the cause-level fix. If the cue is the arm stopping at its own set point, which in target happens higher, the arm's position target or anticipation is what differs.

```python
def aligned(D, idxs, pre=15, post=8):
    VZ=[];VXY=[];REL=[];A7=[];GQ=[]
    for e in idxs:
        o=D['obs'][e]; a=D['actions'][e]; tc=onset_from_a7(a[:,7])
        if tc is None or tc<pre+2: continue
        eef=o[:,F['eef_pos']]; cube=o[:,F['cube_pos']]
        v=np.gradient(eef,0.05,axis=0)
        w=slice(tc-pre,tc+post)
        VZ.append(v[w,2]); VXY.append(np.linalg.norm(v[w,:2],axis=1)); REL.append(cube[w,2]-eef[w,2]); A7.append(a[w,7]); GQ.append(o[w,F['gripper_qpos']][:,0])
    m=lambda X: np.mean(X,0)
    return pd.DataFrame({'t':np.arange(-pre,post),'vz':m(VZ)*100,'vxy':m(VXY)*100,'rel':m(REL)*100,'a7':m(A7),'gq':m(GQ)*100}).round(2).set_index('t')
print(pd.concat({'target':aligned(tg,range(20)),'train':aligned(tr,range(100))},axis=1).to_string())
# map a7 joint-vel sensitivity into eef-velocity space at onset states
Son=np.vstack([tg['obs'][e][onset_from_a7(tg['actions'][e][:,7])-2:onset_from_a7(tg['actions'][e][:,7])+1] for e in range(20)])
_,Kv_on,Ka_on=policy_jac(W,Son,Jpre)
Je=Jpre[0:3]  # eef_pos rows (3x7)
w_,res,_,_=np.linalg.lstsq(Je.T,Kv_on[7],rcond=None)
print("a7 sens. to eef velocity (per m/s) x,y,z:",np.round(w_,2)," frac of joint-vel sensitivity explained:",round(1-np.sum((Je.T@w_-Kv_on[7])**2)/np.sum(Kv_on[7]**2),3))
w2,_,_,_=np.linalg.lstsq(Je.T,Ka_on[7],rcond=None)
print("a7 sens. to eef accel (per m/s^2 via joint_acc) x,y,z:",np.round(w2,3)," frac:",round(1-np.sum((Je.T@w2-Ka_on[7])**2)/np.sum(Ka_on[7]**2),3))
```