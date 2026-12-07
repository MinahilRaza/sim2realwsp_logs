HYPOTHESIS: the policy closes the gripper when it perceives low joint velocities (its "arrived" cue) and uses velocity feedback for the arm; the target arm's velocity response is only ≈0.62× of training for the same commands (2-step dead time, half stiffness), so the cue fires too early and the coordination breaks.

The quaternion conventions are now clear (eef_quat sign chosen so that x>0; milk_to_eef_quat = q_eef⁻¹·q_milk with w>0, lagged one step), but the lagged relative-position model has a 9 mm 95th-percentile error, so the exact lag structure of milk_to_eef_pos is not yet right (it matters because this field is a strong input). I will test alternative combinations (which of the milk position, the eef position and the rotation is lagged) against the recorded values and pick the one with the smallest error; then I will model the finger dynamics and the joint_acc filter.

```python
o=tr['obs'][0]
def test(fm, fe, fr):
    er=[]
    for t in range(2,500):
        R=quat_to_R(o[t-fr,52:56]); pred=R.T@(o[t-fm,7:10]-o[t-fe,49:52]); er.append(np.abs(pred-o[t,0:3]).max())
    er=np.array(er); return np.median(er), np.percentile(er,95), er.max()
for fm in [0,1,2]:
    for fe in [0,1,2]:
        for fr in [0,1,2]:
            m,p,mx = test(fm,fe,fr)
            if p<0.006: print('lag milk',fm,'eef',fe,'rot',fr,'median %.5f p95 %.5f max %.5f'%(m,p,mx))
print('baseline (1,1,1):', test(1,1,1))
# where are the large errors in (1,1,1)? relation to eef speed?
er=np.array([np.abs(quat_to_R(o[t-1,52:56]).T@(o[t-1,7:10]-o[t-1,49:52])-o[t,0:3]).max() for t in range(2,500)])
sp = np.linalg.norm(o[2:,49:52]-o[1:-1,49:52],axis=1)
print('corr err vs eef speed', np.corrcoef(er, sp)[0,1], ' err top steps', np.argsort(er)[-5:]+2, np.round(np.sort(er)[-5:],4))
```