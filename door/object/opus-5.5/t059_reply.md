HYPOTHESIS: The target handle (latch) has a return spring that the training handle lacks; the hinge has no closer. The policy was trained on a handle that stays where it is pushed, so it never learned to keep pressure on the lever: under the spring's restoring torque the gripper is pushed off, the policy's actions fade in the displaced states, and the handle springs back.

The hinge result rules out a door closer. In target episode 7 the door stayed at 0.182 rad for 200 steps with the gripper away. Its earlier fall from 0.28 coincided with negative (pushing) actions. Training hinge angles never decrease at all. So the change sits in the handle.

To size the spring in units the policy acts in, I will use quasi-static moments. With the joint impedance controller re-centred at q + 0.05a every step, a static arm with nonzero action means the commanded push is balanced by an external torque. So I will select steps where the arm and handle are nearly motionless, the latch is closed, and the gripper is at the handle. Then I will plot the action component along the turning direction against handle angle in both environments. A rising action-versus-angle relation in the target, flat in training, would confirm the spring and give its stiffness in action units.

```python
dirn_full = Atr_[:,:7].mean(0); u = dirn_full/np.linalg.norm(dirn_full)
print('turning direction u', u.round(2))
for name,o,a in [('train',otr,atr),('target',otg,atg)]:
    jv=np.abs(o[:,:-1,S('joint_vel')]).max(-1); h=o[:,:,hq][...,0]; dh=np.abs(np.diff(h,axis=1)); hgv=o[:,:-1,hg][...,0]
    d=np.linalg.norm(o[:,:-1,S('handle_to_eef_pos')],axis=-1)
    s=(jv<0.03)&(dh<0.002)&(hgv<0.05)&(d<0.06)&(h[:,:-1]>0.05)
    print(name,'quasi-static n',s.sum())
    for lo,hi in [(0.05,0.3),(0.3,0.6),(0.6,0.9),(0.9,1.2),(1.2,1.6)]:
        ss=s&(h[:,:-1]>=lo)&(h[:,:-1]<hi)
        if ss.sum()>3:
            A=a[:,:-1][ss][:,:7]
            print(f'   hq[{lo},{hi}) n={ss.sum():4d}  a.u mean {(A@u).mean():+.2f}  a mean {A.mean(0).round(2)}  dist {d[ss].mean():.3f}')
```