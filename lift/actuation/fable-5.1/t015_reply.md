HYPOTHESIS: the policy's close decision is velocity-conditioned ("slow descent ⇒ near the cube ⇒ close"); in the target the arm descends at ~0.72× speed with a different per-joint velocity pattern, so a[7] turns positive 1–2 cm too high.

Swapping only joint_vel flips 61% of the premature close votes to negative (mean a[7] 0.30 → −0.04, versus −0.38 for the matched training states), so the velocity pathway is causally responsible. But uniform scaling of joint_vel by 1.4 earlier did not reduce a[7] at descent states, so it must be the per-joint pattern, not the overall magnitude, that matters: I now compare the mean joint-velocity vectors of the target votes with their matched training states, and compute the local sensitivity of a[7] to each joint-velocity component (finite-difference forward passes), to see which joints' velocities push a[7] positive in the target. This tells me whether a per-joint rescaling/offset of the velocity inputs can restore training-like close timing.

```python
vel_tg=[]; vel_tr=[]; acts_tg=[]
for (i,t) in votes:
    o=tg['obs'][i,t]; dist=np.linalg.norm(pool_obs[:,7:10]-o[7:10],axis=1); j=np.argmin(dist); ot=pool_obs[j]
    vel_tg.append(o[31:38]); vel_tr.append(ot[31:38]); acts_tg.append(tg['actions'][i,t,:7])
vel_tg=np.array(vel_tg); vel_tr=np.array(vel_tr); acts_tg=np.array(acts_tg)
print('mean joint_vel target votes ', vel_tg.mean(0).round(4))
print('mean joint_vel matched train', vel_tr.mean(0).round(4))
print('mean arm actions at votes', acts_tg.mean(0).round(2))
# sensitivity of a7 (pre-clip) to each velocity component at vote states
def out_preclip(Wd, obs):
    return policy_forward(Wd, obs)[5]
O=np.array([tg['obs'][i,t] for (i,t) in votes])
sens=[]
for j in range(7):
    Op=O.copy(); Op[:,31+j]+=0.02
    Om=O.copy(); Om[:,31+j]-=0.02
    sens.append(((out_preclip(W,Op)-out_preclip(W,Om))[:,7]/0.04).mean())
print('d a7 / d joint_vel_j (per rad/s):', np.round(sens,2))
# effect of setting target velocities to training pattern per joint individually
for j in range(7):
    Oc=O.copy(); Oc[:,31+j]=vel_tr[:,j]
    print('swap joint', j, 'mean a7 %.3f frac neg %.2f'%(policy_act(W,Oc)[:,7].mean(), (policy_act(W,Oc)[:,7]<0).mean()))
# uniform scaling of velocities at vote states
for s in [1.2,1.4,1.6,2.0]:
    Oc=O.copy(); Oc[:,31:38]*=s
    print('scale %.1f mean a7 %.3f frac neg %.2f'%(s, policy_act(W,Oc)[:,7].mean(), (policy_act(W,Oc)[:,7]<0).mean()))
```