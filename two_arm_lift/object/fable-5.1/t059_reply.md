HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach ("push outward and down until the bar blocks the hand, then close") lands the fingertips on the loop/rim while still inboard, and because it keeps pushing down with saturated commands the friction of that contact stops the outward slide, so the hand never reaches the bar.

The servo field shows the policy is not a converging servo: it pushes outward in every rel_out bin (+4 to +18 mm/step even when already outside the bar) and drifts sideways, relying on the bar as a mechanical stop; a hover-until-aligned gate would therefore overshoot the bar and the world-frame box test is yaw/side-offset fragile, so I abandon it. The minimal, yaw-independent fix is a "fingertip clearance" gate: when the gripper is within ~3.5 cm above the handle plane (fingertips at the structure's top) and the pot is not lifted, cancel most of the downward push (add a +z joint action) while leaving the outward push — the fingers then slide over the loop/rim, drop between the bar when they straddle it, the bar blocks the inboard finger as in training and the grasp proceeds; the gate switches itself off once the pot is lifted. It needs only 3 layer-0 units (rel_up thresholds for each arm, pot-lifted) and 2 layer-1 units. Before building it I calibrate the magnitude: actual vertical eef motion per step versus the intended (clipped-action) motion in free approach states, and the policy's gripper-close command as a function of rel_up (to make sure a slower final descent does not break the close timing).

```python
# actual vs intended vertical motion in free approach states (training, t 5..first reach), both arms
rows=[]
for e in range(100):
    for which,col,c in [(0,0,54),(1,1,104)]:
        r=pf[e,col]; tmax = r if r>0 else 40
        for t in range(5,min(tmax,40)):
            v=intended(o_tr,a_tr,e,t,which); dz=o_tr[e,t+1,c+2]-o_tr[e,t,c+2]
            h=np.linalg.norm(o_tr[e,t+1,c:c+2]-o_tr[e,t,c:c+2]); hi=np.linalg.norm(v[:2])
            rows.append((which,v[2],dz,hi,h))
rows=np.array(rows)
for which in [0,1]:
    r=rows[rows[:,0]==which]
    print(f'arm{which}: intended z mean {1000*r[:,1].mean():.1f} mm/step, actual dz mean {1000*r[:,2].mean():.2f}; ratio actual/intended (sum) {r[:,2].sum()/r[:,1].sum():.3f}; horizontal: intended {1000*r[:,3].mean():.1f}, actual {1000*r[:,4].mean():.2f}, ratio {r[:,4].sum()/r[:,3].sum():.3f}')
# close command vs rel_up (training, states before first grasp for that arm, within 3cm horizontally)
for which,col,gc in [(0,2,7),(1,3,15)]:
    ups=[];cl=[]
    for e in range(100):
        g=pf[e,col]; tmax=g if g>0 else 150
        for t in range(5,tmax):
            r=o_tr[e,t,13:16] if which==0 else o_tr[e,t,16:19]
            if np.linalg.norm(r[:2])<0.04: ups.append(r[2]); cl.append(a_tr[e,t,gc])
    ups=np.array(ups); cl=np.array(cl)
    print(f'arm{which} close cmd vs rel_up (pre-grasp, horiz<4cm): ', [ (f'[{lo:+.1f},{hi:+.1f})cm', round(float(cl[(ups>=lo/100)&(ups<hi/100)].mean()),2), int(((ups>=lo/100)&(ups<hi/100)).sum())) for lo,hi in [(-6,-4),(-4,-3),(-3,-2),(-2,-1),(-1,0),(0,1),(1,2)] ])
```