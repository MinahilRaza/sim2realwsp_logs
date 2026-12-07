HYPOTHESIS: A 2-step (100 ms) delay on all 8 action channels makes the reactive policy act on stale state; since motion over the delay is well predicted by the current joint velocity, a first-layer "look-ahead" (feeding the network the observation extrapolated about 0.1 s ahead) should restore the timing the policy was trained for.

Two findings. First, in the target, q[t+2] - q[t] ≈ 0.08-0.10 s × qdot[t] with R² of 0.59-0.98 per joint, i.e. constant-velocity extrapolation over exactly the 2-step delay (0.1 s) is a good predictor of where the arm will be when the current action takes effect. Second, the policy's actions depend substantially on joint velocity, joint acceleration, joint positions (raw, cos, sin), gripper-to-cube vector and eef pose, so a predictor has to update all geometric fields consistently. Before building it I need the kinematic relations to project joint motion onto the derived fields: the sign convention of gripper_to_cube_pos, and how eef_pos, eef_quat and eef_quat_site change with joint displacement. I'll fit these as data models of the robot's kinematics, using linear regression of the field changes on joint changes in training data, and report R². I'll also measure how much sin(q) and cos(q) vary, to decide whether a fixed linearization point for the cos/sin channels is accurate enough.

```python
o = obs_tr
print('g2c vs cube-eef max err', np.abs(o[:,7:10]-(o[:,0:3]-o[:,45:48])).max(), ' vs eef-cube', np.abs(o[:,7:10]-(o[:,45:48]-o[:,0:3])).max())
# kinematic local-linear model: d(field) over 2 steps vs dq over 2 steps (train + target data, all phases)
def kin_fit(field, data_list):
    X=[];Y=[]
    for d in data_list:
        ob=d['obs']; q=ob[:,:,10:17]; f=ob[:,:,field]
        X.append((q[:,2:]-q[:,:-2]).reshape(-1,7)); Y.append((f[:,2:]-f[:,:-2]).reshape(-1,f.shape[-1]))
    X=np.concatenate(X); Y=np.concatenate(Y)
    J,*_=np.linalg.lstsq(X,Y,rcond=None)
    r2=1-((Y-X@J)**2).sum(0)/((Y-Y.mean(0))**2).sum(0)
    return J, r2
for nm in ['eef_pos','eef_quat','eef_quat_site']:
    J,r2=kin_fit(OBS_FIELDS[nm],[tr,tg]); print(nm,'r2',r2.round(4))
# check cos/sin linearization quality: dcos ~ -sin(q)*dq ; with fixed sin at mean
q=obs_tr[:,10:17]
print('mean sin q', np.sin(q).mean(0).round(3), 'std', np.sin(q).std(0).round(3))
print('mean cos q', np.cos(q).mean(0).round(3), 'std', np.cos(q).std(0).round(3))
# quats: check sign continuity
print('eef_quat sample', obs_tr[0,::100,48:52].round(3)); print('eef_quat_site sample', obs_tr[0,::100,52:56].round(3))
```