HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's descent is feed-forward and independent of horizontal alignment, so in the target the fingertips reach the structure height while still inboard of the bar and the arm stalls pushing down.

The hold-phase rel_up (5th pct −1.3 cm) overlaps the stall-state rel_up (median −1.9 cm), so "eef above the bar" is not a safe off-switch; the gripper opening (open ≈0.04 while approaching/stalled, closed ≈0.012–0.016 on the bar) is the physically right "not yet holding" condition and I will check its separability. The box threshold must keep the outboard finger clear of the bar in the worst yaw case (out ≤ ~2 cm → t ≈ 1.5 cm), which requires that the policy's horizontal servo actually converges to within 1.5 cm when it is allowed to hover; I now check the servo field near zero offset (intended out/side motion in 1 cm bins of rel_out/rel_side) for a bias or dead-zone, verify the finger-opening axis from the eef orientation at grasp states (should be along "out"), and check gripper-qpos separability between approach/stall and hold.

```python
# finger opening axis in handle frame at first-grasp states (training)
def hand_axes(q, base, yaw, tz=0.095):
    p,R=fk(q,base,yaw,tz); Rz=np.array([[np.cos(-np.pi/4),-np.sin(-np.pi/4),0],[np.sin(-np.pi/4),np.cos(-np.pi/4),0],[0,0,1]]); Rh=R@Rz; return Rh
ax=[]
for e in range(100):
    for which,col in [(0,2),(1,3)]:
        g=pf[e,col]
        if g>0:
            q=o_tr[e,g,19:26] if which==0 else o_tr[e,g,69:76]
            Rh=hand_axes(q,B0 if which==0 else B1, np.pi/2 if which==0 else -np.pi/2)
            yax=Rh[:,1]; zax=Rh[:,2]
            ax.append([abs(to_frame(o_tr,e,g,which,yax)[0]), abs(to_frame(o_tr,e,g,which,yax)[1]), zax[2], abs(to_frame(o_tr,e,g,which,Rh[:,0])[0])])
ax=np.array(ax); print('hand y-axis |out| comp mean %.2f, |side| comp %.2f ; hand z-axis world z %.2f ; hand x-axis |out| %.2f'%tuple(ax.mean(0)))
# servo field near zero (training, t<120, gripper open states only)
Of=o_tr[:,0:120].reshape(-1,119); af=a_tr[:,0:120].reshape(-1,16)
for which in [0,1]:
    gq=Of[:,65] if which==0 else Of[:,115]
    mot=frame_motion(Of,intended_batch(Of,af,which),which); rel=frame_motion(Of, Of[:,13:16] if which==0 else Of[:,16:19], which)
    m=gq>0.03
    print(f'arm{which} (gripper open states): rel_out bin -> mean intended out-motion mm/step; rel_side bin -> side-motion')
    for lo,hi in [(-0.03,-0.02),(-0.02,-0.01),(-0.01,0),(0,0.01),(0.01,0.02),(0.02,0.03)]:
        s1=m&(rel[:,0]>=lo)&(rel[:,0]<hi); s2=m&(rel[:,1]>=lo)&(rel[:,1]<hi)
        print(f'   [{100*lo:+.0f},{100*hi:+.0f}) cm: out-motion {1000*mot[s1,0].mean():+6.1f} (n={s1.sum()})   side-motion {1000*mot[s2,1].mean():+6.1f} (n={s2.sum()})')
# gripper qpos separability
appr_q=[]; hold_q=[]; stall_q=[]
for e in range(100):
    for which,col,c in [(0,2,65),(1,3,115)]:
        g=pf[e,col]; 
        if g>5: appr_q.extend(o_tr[e,8:g,c])
        hold=np.where(tr['phases'][e,:,5]&tr['phases'][e,:,col])[0]; hold_q.extend(o_tr[e,hold,c])
for i in range(20):
    for which,col,c in [(0,2,65),(1,3,115)]:
        g=tg['phase_first_step'][i,col]; tmax=g if g>0 else 500
        stall_q.extend(o_tg[i,20:min(tmax,300),c])
print('gripper finger qpos: approach(train,t>=8) pct 1/5/50:',np.percentile(appr_q,[1,5,50]).round(4),' hold&grasped pct 50/95/99/max:',np.percentile(hold_q,[50,95,99,100]).round(4),' target pre-grasp t>=20 pct 1/5/50:',np.percentile(stall_q,[1,5,50]).round(4))
```