HYPOTHESIS: The target delays every action by 3 steps (150 ms) and the arm controller is softer (kp about halved). The policy's high-gain feedback then enters a limit cycle in the lateral joints (j0, j2), wrist joints (j4, j6) and gripper. It never holds still over the cube, closes at wrong moments and knocks the cube around.

The timelines of seeds 1 and 4 show the approach completing. But the lateral error then swings by ±20–30 mm, j0/j2/j4/j6 saturate and alternate in sign, and the fingers open and close periodically. That matches a delay-induced limit cycle. I still need to see what a clean training grasp looks like, how the gripper command behaves in both environments, and whether an established grasp in the target holds. Holding would suggest no mass or friction change. If grasped cubes slip despite constant closing, there is an additional physical cause.

```python
def tl(D,e,ts):
    o=D['obs'][e];a=D['actions'][e]
    for t in ts:
        g=o[t,O['gripper_to_cube_pos']]*1000
        print(f"t{t:3d} g2c {g[0]:6.1f}{g[1]:6.1f}{g[2]:7.1f} cz {(o[t,2]-0.8)*1000:5.1f} f {o[t,56]*1000:5.1f} a "+' '.join(f'{x:5.2f}' for x in a[t]))
print('TRAIN 1'); tl(tr,1,list(range(0,110,8))+list(range(110,150,4))+[200,499])
i0=0; print('TARGET seed 0 (success)'); tl(tg,0,list(range(0,100,12))+list(range(100,180,5))+[200,300,499])
# statistics
def flips(a): return (np.abs(np.diff(np.sign(a),axis=0))>0).mean(0)
print('train sign flips', flips(tr['actions'][m].transpose(1,0,2)[:100]).mean(0))
print('target sign flips', flips(tg['actions'].transpose(1,0,2)[:100]).mean(0))
# step-to-step rms in approach
print('rms da train',np.sqrt((np.diff(tr['actions'][m][:,20:90],axis=1)**2).mean((0,1))))
print('rms da targ ',np.sqrt((np.diff(tg['actions'][:,20:90],axis=1)**2).mean((0,1))))
```