HYPOTHESIS: the gripper actuator integrates sign(a[7]) (any positive a[7] closes the fingers a step), and in the slow target arm the policy's a[7] turns positive while the gripper is still ~2–3 cm above the cube; the partially closing fingers then feed back (gripper_qpos/qvel) and make the policy stop the arm early, so the grasp closes on the cube's upper edge.

No single field swap restores the full descent command at the target's stop point, but the largest contributors are the gripper state (qvel, qpos) and joint velocities: the fingers are already closing when the arm is stopped, i.e. finger closure is the commitment signal. Finger closure is driven by the sign of a[7] (robosuite's Panda gripper moves its target by a fixed step per control step in the direction of sign(a[7]); I will verify this against the data: finger target change vs a[7] magnitude). So the key quantity is where in the descent a[7] first turns positive. I will now compare, for all 20 matched pairs, the gripper-to-cube height at which a[7] first becomes positive (and the fraction of positive a[7] in g2c_z bins during the descent) between environments, and also verify that the gripper closing per step is independent of |a[7]|. If the target shows positive a[7] at higher g2c_z, the fix must delay the close decision in the slow-arm regime.

```python
# verify gripper step response independent of |a7|
def grip_resp(d, eps):
    obs=d['obs'][eps]; act=d['actions'][eps]
    q=obs[:,:,56]; dq=q[:,2:]-q[:,1:-1]; a=act[:,:-2,7]
    out={}
    for lo,hi in [(0.0,0.2),(0.2,0.5),(0.5,0.9),(0.9,1.01)]:
        m=(a>=lo)&(a<hi)&(q[:,:-2]>0.034)
        out[(lo,hi)]=(dq[m].mean().round(5), m.sum())
    return out
print('train close step by |a7| bin (fingers open>0.034):', grip_resp(tr, slice(0,100)))
print('target:', grip_resp(tg, slice(0,20)))
# a7 sign vs g2cz during descent (before fingers < 0.035 first time after t>40)
def first_close_height(d,i):
    o=d['obs'][i]; a=d['actions'][i]
    for t in range(40,499):
        if a[t,7]>0: return t, o[t,9], o[t,47]-o[t,2]
    return -1,np.nan,np.nan
print('ep: train (t, g2cz, eef-cube z) at first a7>0 | target')
for i in range(20):
    print(i, np.round(first_close_height(tr,i),3), np.round(first_close_height(tg,i),3))
bins=np.arange(-0.08,0.011,0.01)
def pos_frac(d,eps):
    o=d['obs'][eps]; a=d['actions'][eps]
    m=(o[:,:,56]>0.035)&(np.arange(500)[None,:]>30)   # fingers open: approach phase
    z=o[:,:,9][m]; p=(a[:,:,7][m]>0)
    idx=np.digitize(z,bins)
    return [ (p[idx==k].mean().round(2) if (idx==k).sum()>0 else np.nan, (idx==k).sum()) for k in range(1,len(bins))]
print('bins', bins.round(2))
print('train pos frac', pos_frac(tr,slice(0,100)))
print('target pos frac', pos_frac(tg,slice(0,20)))
```