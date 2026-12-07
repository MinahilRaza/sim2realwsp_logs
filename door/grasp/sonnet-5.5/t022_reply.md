HYPOTHESIS: two things differ in the target. First, the grip on the lever is systematically weaker, which produces the slip in 18 of 18 episodes. Second, the policy's reach and turn phases are occasionally stuck in both environments, which is the intrinsic failure mode. The remaining question is whether the target-specific slip causes actual failures or only degrades margins.

The hinge profile shows that during the pull (hinge 0.1–0.26) the door speed is unchanged and the target hand slides about 0.3 mm/step further along y than the lever (finger 1 yields from 0.026 to 0.036). So the slip changes the grasp but not the opening speed. Therefore the success difference must come from failures. I'll examine the stalled episodes (training 9, 11, 34, 49, 56, 78 and target 5, 14) in detail: where the hand is relative to the handle, the finger state, the actions, and how the stall relates to the initial door pose.

```python
np.set_printoptions(linewidth=250, precision=4, suppress=True)
fail_tr=[9,11,34,49,56,78]; fail_tg=[5,14,1]
def describe(O,A,i,name):
    d=np.linalg.norm(O[i,:,10:13],axis=1); h=O[i,:,hq]
    print(f"--- {name} ep {i}: dmin {d.min():.3f} at t={d.argmin()}, hmax {np.abs(h).max():.2f}, hinge max {O[i,:,hg].max():.3f}")
    ts=[60,100,150,200,300,400,499]
    print(" t       ",ts)
    print(" h2e xyz ",np.round(O[i,ts,10:13],3).tolist())
    print(" q1,q2   ",np.round(O[i,ts][:,[60,61]],3).tolist())
    print(" a7      ",A[i,ts,7].round(2),"  |a_arm|",np.linalg.norm(A[i,ts,:7],axis=1).round(2))
    print(" handle  ",h[ts].round(2))
for i in fail_tr[:4]: describe(O_tr,A_tr,i,'train')
for i in fail_tg: describe(O_tg,A_tg,i,'target')
# initial pose descriptors
def init_desc(O):
    dp=O[:,0,0:3]; hp=O[:,0,3:6]; rel=hp-dp
    yaw=np.arctan2(rel[:,1],rel[:,0])
    return dp, yaw, O[:,0,14:21]
dp_tr,yaw_tr,q0_tr=init_desc(O_tr); dp_tg,yaw_tg,q0_tg=init_desc(O_tg)
print("yaw train fails",yaw_tr[fail_tr[:6]].round(3),"all train yaw mean/std",yaw_tr.mean().round(3),yaw_tr.std().round(3))
print("yaw target fails",yaw_tg[fail_tg].round(3))
print("door_pos train fails",dp_tr[fail_tr].round(3).tolist()); print("door pos mean",dp_tr.mean(0).round(3),"std",dp_tr.std(0).round(3))
print("door_pos target fails",dp_tg[fail_tg].round(3).tolist())
```