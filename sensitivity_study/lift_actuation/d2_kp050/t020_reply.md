HYPOTHESIS: Through the 2-step action delay and the halved controller stiffness, the target arm descends about 0.7x slower; the policy's close decision depends on its velocity and acceleration inputs, so it fires about 1.1 cm higher above the cube (median gripper-to-cube z of -2.2 vs -1.1 cm), the fingers grip the top of the cube (held offset -1.0 vs -0.1 cm), and the cube ends low or slips.

Across all 20 matched pairs the shift is systematic: in the target the sustained close command starts at a median gripper-to-cube z of -2.23 cm vs -1.11 cm in training, the descent speed at that moment is 1.65 vs 2.30 mm/step (ratio 0.72, matching the stiffness change), and the final held offset is -1.02 vs -0.11 cm. The worst grasp heights belong to the failures: episodes 1, 2 and 4 close at -3.1 to -3.7 cm, and episode 15 ends with a hold offset of -3.6 cm. To test causally which inputs move the close decision, I'll re-evaluate the original policy on recorded descent states with counterfactual inputs and find the gripper-to-cube height at which a7 first turns sustainedly positive. On target states: joint_vel ×√2 (training-equivalent speed), joint_acc ×2, and both. On training states, the reverse: joint_vel ×0.71. If velocity scaling moves the close height by roughly the observed 1.1 cm in the right direction in both tests, the velocity-reading pathway is the cause.

```python
def close_height(W, d, e, mod=None, t_lo=None):
    o=d['obs'][e].astype(np.float64).copy()
    if mod is not None: o=mod(o)
    a7=policy_forward(W,o)[5][:,7]
    oo=d['obs'][e]; dist=np.linalg.norm(oo[:,7:10],axis=1)
    for t in range(1,480):
        if dist[t]<0.07 and a7[t]>0 and (a7[t:t+4]>0).sum()>=3: return oo[t,9]*100, t
    return np.nan, -1
def scale_fields(fields_scales):
    def f(o):
        for nm,k in fields_scales:
            o[:,F[nm]] = o[:,F[nm]]*k
        return o
    return f
tests = {'orig':None, 'vel*1.41':scale_fields([('joint_vel',1.414)]), 'acc*2':scale_fields([('joint_acc',2.0)]),
         'vel*1.41,acc*2':scale_fields([('joint_vel',1.414),('joint_acc',2.0)]), 'acc*0':scale_fields([('joint_acc',0.0)]),
         'gqvel*0':scale_fields([('gripper_qvel',0.0)])}
res={}
for nm,mod in tests.items():
    res[nm]=[close_height(Worig,tg,e,mod)[0] for e in range(20)]
R=pd.DataFrame(res); print('TARGET states: close height gz (cm)'); print(R.round(2).T.to_string()); print(R.median().round(2))
res2={}
for nm,mod in {'orig':None,'vel*0.71':scale_fields([('joint_vel',0.71)]),'acc*0.5':scale_fields([('joint_acc',0.5)]),'vel*0.71,acc*0.5':scale_fields([('joint_vel',0.71),('joint_acc',0.5)])}.items():
    res2[nm]=[close_height(Worig,tr,e,mod)[0] for e in range(100)]
R2=pd.DataFrame(res2); print('TRAIN states median close height'); print(R2.median().round(2)); print('nan count', R2.isna().sum().to_dict())
```