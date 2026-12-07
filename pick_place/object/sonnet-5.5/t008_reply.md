HYPOTHESIS: The target carton is shorter (same width; its centre and top sit lower: resting centre 0.862 vs 0.881 m in both bins), so the policy's learned grip height, which ends up about 5 cm above the carton centre in training, lands at or above the top of the shorter carton in the target. Fingers close on the narrow gable top or on air, or the descending hand knocks the carton over.

Finger width during carry is identical (median 0.0439 in both), so the carton is not narrower; only the height or vertical placement changed. The placed carton rests 1.65 cm lower in the target bin too (0.8624 vs 0.8789). During grasps the grip site sits about 2.8-3.2 cm above the carton centre in the target versus 5.2-5.3 cm in training. My tilt measure assumed the carton's local z-axis is vertical, which seems wrong (55% of training steps show "tilt > 30°"), so I'll redo tilt relative to the initial orientation. To tell "shorter carton" from "lower floor", I'll check the resting z of tipped cartons (floor + half-width) and the lowest eef z reached in each environment. A tipped target carton resting near 0.825 means the floor is unchanged and the carton is shorter.

```python
def tilt_series(ob):
    q = ob[...,O['milk_quat']]
    E,T,_ = q.shape
    R = Rr.from_quat(q.reshape(-1,4)).as_matrix().reshape(E,T,3,3)
    up_obj = np.einsum('eji,j->ei', R[:,0], np.array([0,0,1.]))  # world z in object frame at t0
    up_t = np.einsum('etij,ej->eti', R, up_obj)
    return np.degrees(np.arccos(np.clip(up_t[...,2],-1,1)))
ttr = tilt_series(otr); ttg = tilt_series(otg)
print('up axis in obj frame (train ep0):', np.round(np.einsum('ji,j->i', Rr.from_quat(otr[0,0,O['milk_quat']]).as_matrix(), np.array([0,0,1.])),3))
for name,tt,ob in [('train',ttr,otr),('target',ttg,otg)]:
    mz = ob[...,O['milk_pos']][...,2]
    tipped = tt>70
    print(name,'episodes ever tipped>70:', (tipped.any(1)).sum(),'/',len(tt))
    if tipped.any():
        # resting tipped: tipped and carton nearly static
        v = np.abs(np.diff(mz,axis=1))
        m = tipped[:,1:] & (v<1e-4) & (mz[:,1:]<0.87)
        print('  resting tipped carton z: median %.4f min %.4f max %.4f n=%d'%(np.median(mz[:,1:][m]),mz[:,1:][m].min(),mz[:,1:][m].max(),m.sum()))
    ez = ob[...,O['eef_pos']][...,2]
    print('  min eef z over all: %.4f, p1 %.4f'%(ez.min(), np.percentile(ez.min(1),10)))
print('target per-episode max tilt:', np.round(ttg.max(1)).astype(int))
print('train(matched) max tilt:', np.round(ttr[seeds].max(1)).astype(int))
```