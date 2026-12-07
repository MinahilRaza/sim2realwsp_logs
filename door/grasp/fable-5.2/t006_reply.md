HYPOTHESIS: The arm and gripper are unchanged; the door assembly resists more in the target (a stronger restoring torque on the handle spring and/or on the hinge), so the policy's holding force is too small: the handle pushes the gripper's outer finger to its limit, the handle un-turns and the door creeps closed.

The finger traces show how the policy holds the handle: finger 1 closes fully while finger 0 is pushed outward by the handle, to 0.035 m in training but all the way to its 0.040 m joint limit in the target, in a static hold. Free-space gripper and arm motion in the first steps are identical, so the gripper is not weaker; the load on it is larger, which means the door mechanism pushes back harder. I do not yet know whether the extra load comes from the handle's return spring or from the hinge. To separate these, I will look for segments where the handle or the door moves without the gripper nearby (free return of the handle after a slip, free coasting of the door) and compare their dynamics between environments, and I will also compare the slow drift of hinge and handle angles late in the episode against the commanded actions. A faster free return of the handle in the target would implicate the handle spring; a door that moves toward closed with no gripper contact would implicate a hinge spring.

```python
def free_segments(O, name, dthr=0.06, max_show=12):
    # handle returning freely: gripper far from handle, handle angle > 0.05 and decreasing
    shown=0
    for e in range(O.shape[0]):
        d = np.linalg.norm(O[e,:,10:13],axis=1)
        h = O[e,:,13]
        mask = (d>dthr)&(np.abs(h)>0.05)
        idx = np.where(mask)[0]
        if len(idx)<3: continue
        # split into contiguous runs
        runs = np.split(idx, np.where(np.diff(idx)>1)[0]+1)
        for r in runs:
            if len(r)>=3 and shown<max_show:
                print(f'{name} ep{e} t{r[0]}-{r[-1]} d {d[r[0]]:.3f} handle', h[r[0]:r[0]+12].round(3), 'hinge', O[e,r[0]:r[0]+12:3,6].round(4))
                shown+=1
free_segments(To, 'train ')
free_segments(Go, 'target')

# all episodes where handle drops by >0.1 within 5 steps anywhere (slips)
def slips(O, name):
    out=[]
    for e in range(O.shape[0]):
        h = O[e,:,13]
        dh = h[5:]-h[:-5]
        t = np.where(dh<-0.15)[0]
        if len(t): out.append((e,int(t[0]),float(h[t[0]]),float(np.linalg.norm(O[e,t[0],10:13]))))
    print(name, 'slip events (ep, t, handle, d):', [(e,t,round(h,2),round(d,3)) for e,t,h,d in out])
    return out
s_tr = slips(To,'train '); s_tg = slips(Go,'target')
```