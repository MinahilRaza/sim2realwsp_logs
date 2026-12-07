HYPOTHESIS: The target gripper has a much lower finger force limit (about a quarter of nominal, finger speed capped at 0.050 m/s); the policy approaches with the gripper closed and opens it while already touching the handle, and the weak finger cannot push open against the handle, so in some episodes the handle never gets between the fingers and the policy stays stuck.

Episode 5 shows the mechanism clearly. In training, between t=40 and t=60 the fingers open to 0.038 / -0.038 around the handle while the grip site moves to within 0.02 m, and the handle turn proceeds. In the target twin, with the same open command (-1.0), finger 0 stalls at 0.023 and then 0.019 for the rest of the episode while finger 1 opens fully; the distance stays at 0.035 m, the handle only reaches 0.19 rad and the arm pushes with a saturated joint-4 action forever. So finger 0 is blocked by the handle on its outer side, and it lacks the force to open. The printout was cut before episode 14, and I have not yet seen episode 1. I will now express the handle position in the gripper's own frame using the end-effector quaternion, to identify the finger axis and see whether the handle is inside or outside the fingers at each moment, and print compact traces for target episodes 14 and 1. If the handle sits outside finger 0 in the stuck episodes and inside in the successful ones, the fix should make the gripper open earlier, before contact.

```python
def quat_to_R(q):  # xyzw
    x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    R = np.stack([np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],-1),
                  np.stack([2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],-1),
                  np.stack([2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],-1)],-2)
    return R
def h_local(O, sl=slice(56,60)):
    R = quat_to_R(O[...,sl])           # world_from_local
    v = O[...,10:13]                   # handle - eef in world
    return np.einsum('...ji,...j->...i', R, v)   # R^T v
print('quat norms', np.linalg.norm(To[0,0,52:56]), np.linalg.norm(To[0,0,56:60]), To[0,0,52:60])
for sl,name in [(slice(52,56),'eef_quat'),(slice(56,60),'eef_quat_site')]:
    HL = h_local(To, sl)
    # hold phase in training: handle clamped; clamp centre along finger axis = (f0+f1)/2
    m = (To[:,:,13]>1.4)&(np.arange(500)[None,:]>250)
    centre = ((To[:,:,60]+To[:,:,61])/2)[m]
    X = HL[m]
    print(name, 'corr of clamp centre with local h components:', [np.corrcoef(centre, X[:,k])[0,1].round(3) for k in range(3)],
          ' mean local h', X.mean(0).round(4), ' mean centre', centre.mean().round(4))
    # turn phase: handle between 0.3 and 1.2
    m2 = (To[:,:,13]>0.3)&(To[:,:,13]<1.2)
    centre2 = ((To[:,:,60]+To[:,:,61])/2)[m2]; X2 = HL[m2]
    print('   turn phase corr:', [np.corrcoef(centre2, X2[:,k])[0,1].round(3) for k in range(3)], ' mean local h', X2.mean(0).round(4), ' mean centre', centre2.mean().round(4),
          ' mean f0', To[:,:,60][m2].mean().round(4), ' mean f1', To[:,:,61][m2].mean().round(4))
```