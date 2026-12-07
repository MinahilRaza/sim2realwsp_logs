HYPOTHESIS: Lower gripper–handle friction in the target. The lever slides out of the fingers under the policy's unchanged commands during turning, the eef drifts out along the lever and away from the door, and the handle stalls before the latch releases.

The data-fitted kinematic model (configuration-dependent Jacobian, R² = 0.9986) lets me convert the policy's joint actions into commanded eef motion: v_cmd = J(q)·0.05·a. I'll express this in the lever frame (radial along the lever, tangential = the pressing direction, axial = out of the door face toward the robot). I'll compare, by handle-angle bin, what the policy commands versus how the eef actually moves in each environment. If the policy commands a steady axial pull, and the eef follows it in the target but not in training (where friction anchors it), the axial pull during turning is what drags the gripper off the lever. That would locate the fix on the arm output and its anticipation of the pull, not on the gripper.

```python
def lever_vecs(O,e):
    pr,n,r=lever_frame(O,e)
    piv=O[e,:,0:3]+pr; u=O[e,:,3:6]-piv; u/=np.linalg.norm(u,axis=1,keepdims=True); t=np.cross(n,u)
    return u,t,np.tile(n,(len(u),1))
def cmd_actual(O,A,e):
    u,t,n=lever_vecs(O,e)
    q=O[e,:,14:21]
    vc=np.array([Jac(q[i])@(0.05*A[e,i,:7]) for i in range(500)])
    va=np.r_[O[e,1:,49:52]-O[e,:-1,49:52], np.zeros((1,3))]
    P=lambda v: np.stack([np.sum(v*u,1),np.sum(v*t,1),np.sum(v*n,1)],1)
    return P(vc),P(va)
for name,O,A in [('tr',O_tr,A_tr),('tg',O_tg,A_tg)]:
    acc={lo:([],[]) for lo in [0.0,0.3,0.6,0.9,1.2]}
    for e in range(20):
        vc,va=cmd_actual(O,A,e)
        for lo in acc:
            m=(O[e,:,13]>=lo)&(O[e,:,13]<lo+0.3)&(O[e,:,6]<0.05)&(np.arange(500)>first[e])
            if m.sum(): acc[lo][0].append(vc[m].mean(0)); acc[lo][1].append(va[m].mean(0))
    for lo,(c,a) in acc.items():
        if len(c): print(name,'hq',lo,'n',len(c),'cmd rad/tang/ax mm/step',(np.mean(c,0)*1000).round(2),' actual',(np.mean(a,0)*1000).round(3))
```