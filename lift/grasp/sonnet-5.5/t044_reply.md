HYPOTHESIS: the target changes a physical property that only matters at contact (cube or finger/table friction, mass, or gripper force). The arm trajectory is identical until about step 85–130, which is when the gripper first closes on the cube. In the failing episodes the cube is no longer cleanly held: fingers stall at about 0.015 with the cube raised 7 mm, which looks like a tilted or pinched cube, or the fingers close to 0 with the cube left on the table.

To pin the mechanism down, I'll compare train and target around the closing moment for several episodes. I'll look at finger positions, the cube's tilt and its offset from the eef, and the finger velocities. Cube tilt is derived from the quaternion.

```python
def tilt_deg(q):  # q = x,y,z,w ; angle between cube z-axis and world z
    x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    zz = 1-2*(x*x+y*y)
    return np.degrees(np.arccos(np.clip(zz,-1,1)))
def show(e, t_a, t_b, step=2):
    print('=== ep', e)
    for t in range(t_a, t_b, step):
        r=[]
        for O in (O_tr, O_tg):
            o=O[e,t]
            r.append(f"cz={o[2]:.3f} tilt={tilt_deg(o[3:7]):5.1f} g2c=({o[7]*100:5.1f},{o[8]*100:5.1f},{o[9]*100:5.1f})cm f=({o[56]*1000:5.1f},{o[57]*1000:6.1f})mm fv={o[58]*1000:6.1f}")
        print(t, 'TR', r[0], '| TG', r[1], '| a7', A_tr[e,t,7].round(2), A_tg[e,t,7].round(2))
show(6, 80, 120, 2)
show(16, 80, 120, 3)
```