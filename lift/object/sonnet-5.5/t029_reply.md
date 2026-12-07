HYPOTHESIS: the larger target cube leaves less clearance between the open fingers and a yawed cube (half-diagonal of about 3.4 cm against a 4 cm half-gap), so the fingertips sometimes land on top of the cube. The hand stalls about 7 mm above the cube top, the policy reads the stall (jump in joint acceleration, drop in speed) as the grasp moment, and it closes the gripper too early.

In eps 6 and 18, the target hand stops descending at eef z ≈ 0.856 m while the matched training episodes continue down to 0.84 m. The joint speed collapses at the same moment and the xy offset is about 1.6 cm, so it is a physical stop and not a reading effect. The stall height, 0.856 - (0.8 + 2×0.0243) ≈ 7 mm above the cube top, looks like a fixed offset. I'll test this across all episodes: find descent stalls (eef z flat for at least 3 steps while still above the cube centre by more than 2 cm), and compare eef z minus cube top, the cube yaw relative to the finger axis, and the lateral offset between target and training.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
def yaw_from_quat(q):  # q = (x,y,z,w)
    x,y,z,w = q[...,0],q[...,1],q[...,2],q[...,3]
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
def find_stall(o, e, tmin=40):
    w = o[e,:,56]-o[e,:,57]
    tc = tmin+np.argmax(w[tmin:]<0.075)
    ez = o[e,:,47]
    for t in range(tmin, tc+1):
        if (-o[e,t,9] > 0.02) and abs(ez[t+1]-ez[t])<0.0006 and abs(ez[t+2]-ez[t+1])<0.0006 and abs(ez[t+3]-ez[t+2])<0.0006 and ez[t]-0.80 < 0.07:
            return t, tc
    return None, tc
rows=[]
for nm,o,n in [('tr',o_tr,100),('tg',o_tg,20)]:
    for e in range(n):
        t,tc = find_stall(o,e)
        hs = np.median(o[e,10:40,2])-0.80
        yaw = yaw_from_quat(o[e,0,3:7]); phi = np.abs(((yaw+np.pi/4)%(np.pi/2))-np.pi/4)   # distance to nearest axis-aligned yaw
        ext = hs*(np.cos(phi)+np.sin(phi))   # half extent along finger axis if hand yaw=0
        if t is not None:
            rows.append((nm,e,t,o[e,t,47]-0.80-2*hs, hs, np.degrees(phi), ext, o[e,t,8], 0.04-ext-abs(o[e,t,8])))
        else:
            rows.append((nm,e,-1,np.nan,hs,np.degrees(phi),ext,np.nan,np.nan))
import pandas as pd
df = pd.DataFrame(rows, columns=['env','ep','t_stall','eef_minus_top','hs','phi_deg','half_ext','g2c_y','margin'])
for env in ['tr','tg']:
    d=df[df.env==env]; s=d[d.t_stall>=0]
    print(env,'n stalls %d / %d'%(len(s),len(d)),' eef-top at stall: mean %.4f sd %.4f'%(s.eef_minus_top.mean(), s.eef_minus_top.std()))
    print(s[['ep','t_stall','eef_minus_top','phi_deg','half_ext','g2c_y','margin']].round(4).to_string(index=False))
```