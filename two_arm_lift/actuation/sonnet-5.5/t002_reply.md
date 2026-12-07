HYPOTHESIS: unknown. The target arms seem to reach their handles earlier (reach0 at about step 12 vs about 20 in training), which hints at faster or stronger arm motion, but this is unconfirmed.

In the target, 10 of 20 episodes fail, and the failure pattern is mostly one arm never grasping its handle (grasp1 never in episodes 7, 8, 9, 10, 14; grasp0 never in 5, 15, 19). The lift phase is often reached around step 40 even without both grasps, and several target episodes reach "success" briefly and then lose it. Reach0 happens earlier in the target than in matched training episodes, which suggests the arm dynamics differ. Possible causes include a different controller gain, action scaling, or joint damping, or a changed pot mass or friction. I will estimate the per-step joint response, Δq per step against action, in both environments with a simple linear regression. I will also compare pot height trajectories. If Δq/a is noticeably larger in the target, that confirms an actuation change. If it is the same, the cause is more likely object-side (mass or friction).

```python
F = {str(n):i for i,n in enumerate(tr['obs_fields'])}
print(tr['obs_fields'])
def jp(d): return np.concatenate([d['obs'][:,:,19:26], d['obs'][:,:,69:76]], axis=2)
def act_arm(d): return np.concatenate([d['actions'][:,:,0:7], d['actions'][:,:,8:15]], axis=2)
for name,d in [('train',tr),('target',tg)]:
    q = jp(d); a = act_arm(d)
    dq = q[:,1:]-q[:,:-1]; aa = a[:,:-1]
    # per-joint regression slope dq vs 0.05*a, using early steps 0-40 (reaching) and later
    for rng in [(0,40),(40,499)]:
        s=[]
        for j in range(14):
            x = 0.05*aa[:,rng[0]:rng[1],j].ravel(); y = dq[:,rng[0]:rng[1],j].ravel()
            s.append(np.dot(x,y)/np.dot(x,x))
        print(name, rng, np.round(s,3))
```