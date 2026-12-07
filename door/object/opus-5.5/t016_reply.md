HYPOTHESIS: Gripper–handle contact transmits less tangential force in the target (lower friction). The policy's light grip (a7 ≈ 0–0.4, a weak position-target squeeze) can't keep the lever between the fingers as it turns: the eef slides toward the lever's pivot or off it, the handle stalls near 1 rad, and the door pull fails.

The gripper behaves like a position actuator with lag. Steady-state opening is set by the current a7 (≈ −0.0028·a7 per step drive; a7 = +1 → fully closed, −1 → open), so squeeze force on a held handle grows with a7. During target turning the policy commands a7 ≈ 0.05 on average versus ≈ 0.35 in training, a weaker squeeze. Next I need the handle geometry to interpret where the gripper is. I'll fit the circle traced by handle_pos (relative to door_pos) as the handle turns (pivot and lever radius). Then I'll express the eef position in the lever frame (radial distance from pivot along the lever, offset across it) during turning in both environments. That should show whether the target eef slides along or off the lever while pressing. If the target eef radius or offset drifts relative to training, that confirms slipping on the lever.

```python
# circle fit for handle_pos relative to door_pos in ep 0 train, hinge small
e=0; O=O_tr[e]; m=(O[:,6]<0.02)&(O[:,13]>0.05)
P=(O[m,3:6]-O[m,0:3]); q=O[m,13]
# plane via SVD
c0=P.mean(0); U,S,Vt=np.linalg.svd(P-c0); nrm=Vt[2]; print('singular',S.round(4),'normal',nrm.round(3))
# 2D coords in plane
e1,e2=Vt[0],Vt[1]; xy=np.stack([(P-c0)@e1,(P-c0)@e2],1)
Am=np.c_[2*xy,np.ones(len(xy))]; bb=(xy**2).sum(1); sol=np.linalg.lstsq(Am,bb,rcond=None)[0]
cxy=sol[:2]; r=np.sqrt(sol[2]+cxy@cxy); pivot=c0+cxy[0]*e1+cxy[1]*e2
print('radius %.4f'%r,'pivot rel door',pivot.round(4),'residual',np.abs(np.linalg.norm(xy-cxy,axis=1)-r).max().round(5))
# angle check: angle of handle vector vs q
v=P-pivot; ang=np.arctan2(v@np.cross(nrm,(v[0]/np.linalg.norm(v[0]))), v@(v[0]/np.linalg.norm(v[0])))
print('angle vs q slope',np.polyfit(q,ang,1).round(3))
print('handle vec at q~0:', (P[np.argmin(q)]-pivot).round(4), 'q',q.min().round(3))
```