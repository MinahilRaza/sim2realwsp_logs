HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach lands the fingertips on the loop/rim while still inboard, and its continued saturated downward push creates friction that stops the outward slide, so the hand never reaches the bar.

The collateral cost of the repurposed units is small (1–4 mm/step change of intended motion, mean bias <1.3 mm/step, versus a natural step-to-step variability of ~21 mm/step), and the float alternation is self-consistent (rising → gate off and the policy resumes down-and-outward; lifted but stationary → gate on). One geometric point matters for judging the hazards of sliding along the structure: the grasp positions in training are not centred on the bar site (grip site 2 cm outside the site in some episodes, 3 cm inboard and 4 cm sideways in others), which suggests the fingers close on the loop's side bars or corners as well as on the front bar, so I need the actual finger-opening axis. I now read it from the observed eef quaternion (robosuite's Panda fingers slide along the gripper frame's y-axis) at the training first-grasp states and express it in the handle frame; the result tells whether the grasped element is the front bar (axis ≈ out) or the side bars (axis ≈ side) and where the fingers are relative to the grip site.

```python
def quat_to_R(q):  # x,y,z,w
    x,y,z,w=q; return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
rows=[]
for e in range(100):
    for which,col in [(0,2),(1,3)]:
        g=pf[e,col]
        if g<0: continue
        for name,qs in [('eef_quat',57 if which==0 else 107),('eef_quat_site',61 if which==0 else 111)]:
            R=quat_to_R(o_tr[e,g,qs:qs+4])
            ax={k:to_frame(o_tr,e,g,which,R[:,k]) for k in range(3)}
            rows.append((which,name,abs(ax[0][0]),abs(ax[0][1]),ax[0][2],abs(ax[1][0]),abs(ax[1][1]),ax[1][2],ax[2][2]))
df_=pd.DataFrame(rows,columns=['arm','quat','x_out','x_side','x_up','y_out','y_side','y_up','z_up'])
print(df_.groupby(['arm','quat']).mean().round(2))
# gripper qpos at grasp and finger separation
gq=[o_tr[e,pf[e,col],65 if w==0 else 115] for e in range(100) for w,col in [(0,2),(1,3)] if pf[e,col]>0]
print('finger qpos at first grasp: pct 10/50/90', np.percentile(gq,[10,50,90]).round(4))
# where is the grip site relative to the handle site at grasp (out, side, up), per arm
for which,col in [(0,2),(1,3)]:
    rr=np.array([to_frame(o_tr,e,pf[e,col],which,relw(o_tr,e,pf[e,col],which)) for e in range(100) if pf[e,col]>0])*1000
    print(f'arm{which} handle-eef at first grasp (mm): out pct10/50/90 {np.percentile(rr[:,0],[10,50,90]).round(0)}, side {np.percentile(rr[:,1],[10,50,90]).round(0)}, up {np.percentile(rr[:,2],[10,50,90]).round(0)}')
```