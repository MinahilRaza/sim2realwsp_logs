HYPOTHESIS: the target pot is larger (handles 2.8 cm higher, 1.4 cm farther out). The approach is a velocity-mode descent with lateral feedback. With the handle 2.8 cm closer below the gripper and 1.4 cm farther out, the fingers meet the handle loop/rim before reaching a graspable configuration and stall on top of it. The exact contact geometry still needs checking.

The radial-misalignment proxy does not separate stalls from clean approaches at any threshold (stall rate 0.15-0.37 across all bins). My assumption about the grasp geometry must be wrong. The training grasp-onset offsets hint at this: robot1 grasps with the grip site about 4.2 cm off the handle centre along x, about the half-width of the 9 cm loop, so it may be gripping a side bar that runs radially. I'll determine the real grasp geometry from the data. I'll compute the finger-motion axis (hand y axis from FK, hand = flange rotated -45°, matching the fitted eef_quat offset) and express it, together with the grip-site position at grasp and at stall onset, in the pot frame (radial / tangential / vertical relative to the handle centre). This will show which bar is grasped and with what finger orientation, and what the fingers rest on in target stalls.

```python
def hand_axes(q,P):
    _,R=fk_full(q,P); Rh=R@QOFF[(0,'eef_quat')]
    return Rh  # columns: hand x,y,z in world
def pot_frame(O,r):
    ax=handle_axis(O,r)   # radial unit (pot centre -> handle)
    tang=np.stack([-ax[...,1],ax[...,0]],-1)
    return ax,tang
def describe(O,r,t):
    qs=slice(19,26) if r==0 else slice(69,76); P=P0 if r==0 else P1
    Rh=hand_axes(O[t,qs],P); ax,tg_=pot_frame(O[t],r)
    g=-g2h(O[t],r)  # eef - handle
    rad=(g[0:2]*ax).sum(); tan=(g[0:2]*tg_).sum()
    fy=Rh[:,1]; fz=Rh[:,2]
    return rad,tan,g[2],abs((fy[0:2]*ax).sum()),abs((fy[0:2]*tg_).sum()),fy[2],fz[2]
rows=[]
for e in range(100):
    for r in (0,1):
        t=pf_tr[e,2+r]
        if t>=0: rows.append(('train-grasp',r)+describe(O_tr[e],r,min(t+1,499)))
for e in range(20):
    for r in (0,1):
        t=contact_onset(O_tg[e],r)
        if t>=0 and g2h(O_tg[e,t],r)[2]<-0.01: rows.append(('target-stall',r)+describe(O_tg[e],r,t))
        t2=tg['phase_first_step'][e,2+r]
        if t2>=0: rows.append(('target-grasp',r)+describe(O_tg[e],r,min(t2+1,499)))
DFG=pd.DataFrame(rows,columns=['kind','r','eef_rad','eef_tan','eef_dz','fing_rad','fing_tan','fing_z','handz_z'])
print(DFG.groupby(['kind','r']).agg(['median','std']).round(3).to_string())
```