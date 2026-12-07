HYPOTHESIS: the gripper command is not the problem. The sign-integrator estimate of the gripper command is 1.0 for 95% of the hold phase in both environments, and width changes do not follow the a_grip flicker. The target difference is physical: a larger, heavier cube that slips and sags after the lift. The policy also sees the cube z and gripper-to-cube z readings shifted by +3.5 mm in the approach, which could occasionally trigger a premature close (ep 2).

Now I'll test the premature-close idea statistically. At the moment the fingers start to close, I'll compare the hand height above the cube centre and above the cube top across training and target episodes, and compute the policy's counterfactual a_grip during the descent if the cube-z and gripper-to-cube-z readings are corrected by -3.5 mm.

```python
import numpy as np
np.set_printoptions(linewidth=250, precision=4, suppress=True)
def close_stats(o, eps):
    rows=[]
    for e in eps:
        w = o[e,:,56]-o[e,:,57]
        tc = 40+np.argmax(w[40:]<0.075)
        if w[tc]>=0.075: continue
        hs = np.median(o[e,10:40,2])-0.80
        rows.append((e, tc, -o[e,tc,9], -o[e,tc,9]-hs, o[e,tc,47]-0.80, hs, o[e,tc,7], o[e,tc,8]))
    return np.array(rows)
C_tr = close_stats(o_tr, range(100)); C_tg = close_stats(o_tg, range(20))
for nm,C in [('train',C_tr),('target',C_tg)]:
    print(nm,'n',len(C),' t_close mean %.1f | eef above cube center at close: mean %.4f sd %.4f | above cube top: mean %.4f sd %.4f | eef above table %.4f | g2c x %.4f y %.4f'%(
        C[:,1].mean(), C[:,2].mean(), C[:,2].std(), C[:,3].mean(), C[:,3].std(), C[:,4].mean(), C[:,6].mean(), C[:,7].mean()))
print('target per-ep: center-dist', C_tg[:,2].round(3)); print('target per-ep: top-dist', C_tg[:,3].round(3))
print('train matched 0-19 center-dist', C_tr[:20,2].round(3))
# counterfactual: policy's a_grip during descent (t 60..close) with cube z / g2c z corrected
rows=[]
for e in range(20):
    tc = int(C_tg[C_tg[:,0]==e][0,1]) if (C_tg[:,0]==e).any() else 90
    rows.append(o_tg[e,max(tc-20,40):tc])
Od = np.concatenate(rows)
b = policy_act(W, Od)
for nm,idx,d in [('cube z -3.5mm',[2],-0.0036),('g2c z -3.5mm',[9],-0.0036),('both',[2,9],-0.0036),('both +3.5mm',[2,9],+0.0036)]:
    O2=Od.copy(); O2[:,idx]+=d
    da=policy_act(W,O2)-b
    print(nm,'descent window: mean d a_grip %.3f (abs %.3f), mean d a_arm'%(da[:,7].mean(), np.abs(da[:,7]).mean()), da[:,:7].mean(0))
```