HYPOTHESIS: The target carton is smaller (it rests with its centre about 1.9 cm lower, consistent with a uniformly scaled-down carton), so the policy's approach and grip, tuned to the 16 cm by 5 cm carton, close the fingers on a narrow part or past it (seed 1: fingers close to 7 mm and the carton is dragged without a two-pad grasp) or knock it over (seed 4).

Up to step ~90 the arm trajectories in the matched failure seeds are identical in both environments, so the arm dynamics are unchanged and the difference only matters at the grasp. In target seed 1 the fingers close almost fully (width 0.014 → 0.007) yet the carton is still dragged and lifted, which suggests pinching the narrow gable top. In target seed 4 the hand bumps the carton and it tips over (centre z falls to 0.838). Next I'll measure finger width during established grasps (train vs target), the eef-carton height offset during grasps, and the carton's tilt from milk_quat. A smaller finger width in target successes would confirm the carton is narrower as well as shorter, i.e. uniformly scaled.

```python
from scipy.spatial.transform import Rotation as Rr
def stats(ob, ph, mask_fn):
    fw = ob[...,O['gripper_qpos']][...,0]-ob[...,O['gripper_qpos']][...,1]
    dz = ob[...,O['eef_pos']][...,2]-ob[...,O['milk_pos']][...,2]
    m = mask_fn(ph)
    return fw[m], dz[m]
for name,ob,ph in [('train',otr,tr['phases']),('target',otg,tg['phases'])]:
    # use phases of the NEXT step = after action; approx with same index
    fw,dz = stats(ob[:,1:], ph[:,:-1], lambda p: p[...,3]==1)  # carry phase
    print(name,'carry: fw median %.4f p10 %.4f p90 %.4f | eef-milk dz median %.4f p10 %.4f p90 %.4f'%(np.median(fw),np.percentile(fw,10),np.percentile(fw,90),np.median(dz),np.percentile(dz,10),np.percentile(dz,90)))
    fw,dz = stats(ob[:,1:], ph[:,:-1], lambda p: p[...,1]==1)
    print(name,'grasp: fw median %.4f p10 %.4f p90 %.4f | dz median %.4f'%(np.median(fw),np.percentile(fw,10),np.percentile(fw,90),np.median(dz)))
    # resting z of carton when placed (back_off)
    m = ph[:,:-1,5]==1
    mz = ob[:,1:,O['milk_pos']][...,2][m]
    print(name,'placed carton z median %.4f'%np.median(mz) if m.any() else 'none')
    # tilt
    q = ob[...,O['milk_quat']].reshape(-1,4)
    zax = Rr.from_quat(q).as_matrix()[:,:,2]
    tilt = np.degrees(np.arccos(np.clip(zax[:,2],-1,1))).reshape(ob.shape[0],500)
    print(name,'fraction of steps tilt>30deg %.3f'%(tilt>30).mean(), 'episodes ever tilted >45:', (tilt.max(1)>45).sum(), '/', ob.shape[0])
```