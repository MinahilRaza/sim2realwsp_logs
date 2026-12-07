HYPOTHESIS: The target gripper's command integrator ramps ~3-4x slower. The policy's close at grasp and open at release are timed for the fast ramp, so the fingers reach the carton too late at grasp and free it too late at release.

The closed-loop gripper replay reproduces the recorded target gaps well wherever the fingers are free (RMSE 0.3-1.2 mm in most episodes; the three large-error cases are where the carton blocked the fingers). It shows a gripper-only anticipation offset helps unevenly.
- At +0.5, several failures close noticeably earlier (seeds 10: 0.059 → 0.051; 14: 0.045 → 0.036; 21: 0.054 → 0.049). Others hardly move (seeds 0: 0.072; 3: 0.069; 18: 0.070), because there the policy holds the gripper firmly open until the bottom.
- At +1.0 all failures reach 0.025-0.054 at lift.

So the useful size of the offset is limited by how narrow the pre-shape may safely get before the fingers pass the carton's top. That limit is the widest carton footprint the fingers meet: in run 37 an offset of +1 pre-closed to ~0.060 in the 0.07-0.09 band. I'll measure the gap at first contact across all training grasps (and target grasps), against the carton's yaw relative to the gripper (from milk_to_eef_quat). If contact widths stay ≤ ~0.05 except for rare diagonal cases, a +1 offset is safe in most episodes. If contacts at ≥0.06 are common, the offset must stay near +0.5 and gripper-only anticipation will not fix the episodes that open late.

```python
def yaw_from_quat(q):  # q = x y z w ; yaw about gripper z
    x,y,z,w=q[...,0],q[...,1],q[...,2],q[...,3]
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
cg=[]; yw=[]
for k in range(100):
    g=grasp_on[k]
    if g<0: continue
    cg.append(tr['obs'][k,g,60]-tr['obs'][k,g,61]); yw.append(yaw_from_quat(tr['obs'][k,g+1,3:7]))
cg=np.array(cg); yw=np.array(yw)
print('train contact gap at grasp onset: percentiles 0,10,25,50,75,90,100:', np.percentile(cg,[0,10,25,50,75,90,100]).round(4))
ym = np.abs(((yw+np.pi/4)%(np.pi/2))-np.pi/4)   # deviation from face-aligned, 0..pi/4
for lo,hi in [(0,0.2),(0.2,0.4),(0.4,0.6),(0.6,0.8)]:
    mm=(ym>=lo)&(ym<hi); print(f'  relative yaw mod 90deg in [{lo},{hi}) rad: n={mm.sum()} contact gap median {np.median(cg[mm]) if mm.any() else np.nan:.4f} max {cg[mm].max() if mm.any() else np.nan:.4f}')
ct=[obs_t[i,tg['phase_first_step'][i,1],60]-obs_t[i,tg['phase_first_step'][i,1],61] for i in range(20) if tg['phase_first_step'][i,1]>=0]
print('target contact gaps', np.round(ct,4))
print('train holding gap (carry) percentiles', np.percentile((tr['obs'][:,:,60]-tr['obs'][:,:,61])[mh],[1,10,50,90,99]).round(4))
```