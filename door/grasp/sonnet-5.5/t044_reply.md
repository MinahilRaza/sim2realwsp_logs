HYPOTHESIS: the target differs in what the policy's observations or actions carry (a velocity or acceleration channel, or an action scaling or delay), rather than in the gripper, whose finger dynamics look identical in the two environments.

The finger response is the same in both environments (q0 recursion 0.994/1.000 with identical command coefficients and residual sd), so the gripper actuator is not the cause. The target does differ at the end: in failing episodes the fingers end up displaced, with finger 0 fully open and finger 1 nearly closed, while the hand sits further from the handle (distance 0.037 vs 0.031). Two things stood out: the early differences are largest in joint_vel, joint_acc and gripper_qvel while joint positions agree to 0.002, and the action differences already start in the first 10 steps. That suggests the observations are not built the same way, or the executed action is not the policy's output. Two checks: (1) does policy_act(original weights, recorded obs) reproduce the recorded actions in both environments, with a per-dimension ratio? (2) are the observation channels self-consistent in both environments (joint_vel against finite differences of joint_pos, joint_acc against finite differences of joint_vel, handle_to_eef against handle_pos − eef_pos)?

```python
import numpy as np
W0 = {n: load_original(n) for n in NAMES}
def pa(O): 
    sh=O.shape; return policy_act(W0, O.reshape(-1,64)).reshape(sh[0],sh[1],8)
P_tr = pa(tr['obs'][:20]); P_tg = pa(tg['obs'])
for nm,P,A in [('train',P_tr,A_tr),('target',P_tg,A_tg)]:
    err = np.abs(P-np.clip(A,-1,1))
    print(nm,'|policy_act - recorded| mean per dim', err.mean((0,1)).round(4), ' max', err.max().round(4))
    # per-dim slope recorded vs policy
    sl=[(P[:,:,j].ravel()@A[:,:,j].ravel())/(P[:,:,j].ravel()@P[:,:,j].ravel()) for j in range(8)]
    print('   slope recorded/policy', np.round(sl,3))
# observation consistency
def consist(O, nm):
    q=O[:,:,F['joint_pos']]; v=O[:,:,F['joint_vel']]; a=O[:,:,F['joint_acc']]
    fd = (q[:,1:]-q[:,:-1])*20     # forward diff
    bd = fd  # velocity at t+1 ~ ?
    res={}
    for lag,lab in [(0,'v_t vs fd(t->t+1)'),(1,'v_{t+1} vs fd(t->t+1)')]:
        vv = v[:,lag:lag+fd.shape[1]] if lag==0 else v[:,1:]
        n=min(vv.shape[1],fd.shape[1]); vv=vv[:,:n]; ff=fd[:,:n]
        res[lab]=[np.corrcoef(vv[:,:,j].ravel(),ff[:,:,j].ravel())[0,1] for j in range(7)]
        res[lab+' slope']=[(vv[:,:,j].ravel()@ff[:,:,j].ravel())/(ff[:,:,j].ravel()@ff[:,:,j].ravel()) for j in range(7)]
    fda=(v[:,1:]-v[:,:-1])*20
    res['acc_{t+1} vs fd(v)']=[np.corrcoef(a[:,1:,j].ravel(),fda[:,:,j].ravel())[0,1] for j in range(7)]
    res['acc slope']=[(a[:,1:,j].ravel()@fda[:,:,j].ravel())/(fda[:,:,j].ravel()@fda[:,:,j].ravel()) for j in range(7)]
    print(nm)
    for k,vv in res.items(): print('  ',k,np.round(vv,3))
    h2e=O[:,:,F['handle_to_eef_pos']]; hp=O[:,:,F['handle_pos']]; ep=O[:,:,F['eef_pos']]
    print('   handle_to_eef - (handle_pos-eef_pos): mean', (h2e-(hp-ep)).mean((0,1)).round(4), 'sd', (h2e-(hp-ep)).std((0,1)).round(4))
    d2e=O[:,:,F['door_to_eef_pos']]; dp=O[:,:,F['door_pos']]
    print('   door_to_eef - (door_pos-eef_pos): mean', (d2e-(dp-ep)).mean((0,1)).round(4), 'sd', (d2e-(dp-ep)).std((0,1)).round(4))
    c=O[:,:,F['joint_pos_cos']]; s=O[:,:,F['joint_pos_sin']]
    print('   cos/sin consistency max err', np.abs(c-np.cos(q)).max().round(5), np.abs(s-np.sin(q)).max().round(5))
consist(O_tr,'TRAIN20'); consist(O_tg,'TARGET')
```