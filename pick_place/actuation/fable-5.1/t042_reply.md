HYPOTHESIS: the target environment has altered arm dynamics (the joints respond more slowly/weakly to the same joint-position commands), so the timed policy sequence runs late and the grasp often fails or is mistimed.

Observations are identical at step 0 and already diverge at step 1 in joint_pos/joint_vel while the first action is identical, so the difference is in the dynamics, not in the observation or initial state. All phases occur later in the target (grasp median ~140 vs ~80), the target success rate is 55% vs 86%, and many target episodes never grasp. I will now quantify the response difference: compare the joint displacement per step produced by the same actions in matched early steps (train vs target), per joint, and check the gripper finger response, to determine whether the effect is a uniform gain reduction (e.g. lower controller stiffness / smaller action scale) or joint-specific. A consistent ratio <1 across joints would confirm a weaker/slower actuation.

```python
otr = tr['obs'][:20]; otg = tg['obs']; atr = tr['actions'][:20]; atg = tg['actions']
jp = OBS_FIELDS['joint_pos']; jv = OBS_FIELDS['joint_vel']; gq = OBS_FIELDS['gripper_qpos']
# first step: same action, compare displacement
d_tr = otr[:,1,jp]-otr[:,0,jp]; d_tg = otg[:,1,jp]-otg[:,0,jp]
print('action step0 identical?', np.abs(atr[:,0]-atg[:,0]).max())
print('mean displacement step0->1 train', np.round(d_tr.mean(0),4))
print('mean displacement step0->1 target', np.round(d_tg.mean(0),4))
print('ratio tg/tr per joint', np.round((d_tg*d_tr).sum(0)/(d_tr*d_tr).sum(0),3))
# joint vel at step1
print('vel step1 train', np.round(otr[:,1,jv].mean(0),3)); print('vel step1 target', np.round(otg[:,1,jv].mean(0),3))
print('ratio vel', np.round((otg[:,1,jv]*otr[:,1,jv]).sum(0)/(otr[:,1,jv]**2).sum(0),3))
# Model of controller: target = q + 0.05 a ; track. Compute, over all steps in each env, regression of delta q on (0.05*a) and on velocity: dq_{t+1} = alpha*(0.05 a_t) + beta*v_t
def fit(o,a):
    q=o[:,:-1,jp]; qn=o[:,1:,jp]; v=o[:,:-1,jv]; act=a[:,:-1,:7]*0.05
    dq=(qn-q).reshape(-1,7); X=np.stack([act.reshape(-1,7), v.reshape(-1,7)],-1)  # per joint
    res=[]
    for j in range(7):
        A=X[:,j,:]; coef,_,_,_=np.linalg.lstsq(A,dq[:,j],rcond=None); res.append(coef)
    return np.array(res)
print('train: dq = c1*(0.05a) + c2*v  per joint\n', np.round(fit(tr['obs'],tr['actions']),3))
print('target:\n', np.round(fit(tg['obs'],tg['actions']),3))
# gripper response: action a7 vs finger displacement
def gfit(o,a):
    g=o[:,:-1,gq].mean(-1); gn=o[:,1:,gq].mean(-1); a7=a[:,:-1,7]
    dg=(gn-g).ravel(); return np.corrcoef(dg,a7.ravel())[0,1], np.polyfit(a7.ravel(),dg,1)
print('gripper train', gfit(tr['obs'],tr['actions'])); print('gripper target', gfit(tg['obs'],tg['actions']))
```