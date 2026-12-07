HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The policy's vertical reaching ignores the handle-height inputs: raising handle z / g2h z by 2.8 cm changes the commanded descent by only about 1 mm per step. Its descent is therefore anchored to its own proprioceptive configuration, and the fingers land on the raised handle loop.

The counterfactuals confirm the policy is nearly blind to handle height. Adding the target offsets to handle z and g2h z changes commanded z by about 1 mm on commands of 15-25 mm. It only nudges the gripper toward closing (+0.15-0.2). Next I'll test whether the vertical command is driven by proprioception. For training approach states I'll create a counterfactual "robot 2.8 cm lower" observation: Δq from the 6-D Jacobian pseudo-inverse, keeping orientation, with exact cos/sin and eef_pos z - 0.028. Then I'll check whether the commanded displacement changes substantially, upward or with less descent. A large response means a proprioceptive recalibration (constant input offset) can lift the whole trajectory. I'll also check how constant Δq is across states, because a constant offset is what a bias edit can implement.

```python
def virtual_robot_shift(obs, r, delta):
    """obs [N,119]; shift robot r's perceived eef by -delta (world) keeping orientation; returns obs and dq"""
    o=obs.copy(); P=P0 if r==0 else P1
    qs = slice(19,26) if r==0 else slice(69,76); base = 19 if r==0 else 69
    dqs=[]
    for n in range(len(o)):
        q=o[n,qs]; J=jac(q,P); dx=np.concatenate([-delta,np.zeros(3)])
        dq=np.linalg.pinv(J)@dx
        # one refinement step
        p1,_=fk_full(q+dq,P); p0,_=fk_full(q,P); err=(p0-delta)-p1
        dq=dq+np.linalg.pinv(J[:3])@err
        dqs.append(dq)
    dqs=np.array(dqs)
    qn=o[:,qs]+dqs
    o[:,base:base+7]=qn; o[:,base+7:base+14]=np.cos(qn); o[:,base+14:base+21]=np.sin(qn)
    eef_sl = slice(54,57) if r==0 else slice(104,107)
    o[:,eef_sl]=fk_world(qn,P)
    return o, dqs
Ssub = O_tr[:,5:30:3].reshape(-1,119)
a0=policy_act(W,Ssub)
o0,dq0=virtual_robot_shift(Ssub,0,np.array([0,0,0.028]))
o01,dq1=virtual_robot_shift(o0,1,np.array([0,0,0.028]))
print('dq robot0 mean',dq0.mean(0).round(4),'std',dq0.std(0).round(4))
print('dq robot1 mean',dq1.mean(0).round(4),'std',dq1.std(0).round(4))
a1=policy_act(W,o01)
for r in (0,1):
    d=cmd_disp(Ssub,a1,r)-cmd_disp(Ssub,a0,r)
    print('proprio -2.8cm both robots: robot',r,'dcmd mean',d.mean(0).round(4),'std',d.std(0).round(4))
```