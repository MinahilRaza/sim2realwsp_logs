HYPOTHESIS: The target environment delays every action by exactly 3 control steps and has a stiffer arm controller (kp about 75, not 50, critically damped), so the policy's feedback is applied to a 150 ms old state with about 1.4 times more kick per step, and the loop oscillates.

The regression is very clean. In the target only lag 3 fits (R² 0.98-1.00 per joint, and lag 3 is best in all 20 episodes), with A≈0.36 and B≈0.121. The training data give lag 0 with A≈0.445 and B≈0.087. The critically damped model gives A=0.368/B=0.1216 for kp=75 and A=0.454/B=0.0878 for kp=50, so both environments match and an action-scale change (A unchanged) is ruled out. The cube settles identically from t=1, so observations are not delayed; the delay is on the action side. Next I look for other differences (cube mass, friction, gripper strength) using contact-phase residuals and finger motion, and I look at where the episodes fail: in approach, in grasp or in the lifted hold. If contact-phase residuals match, the delay and stiffness are the whole story.

```python
# one-step residuals by phase, using free-space model with each env's A,B
Atr=np.array([reg(tr,range(100),0,60,0,j)[0] for j in range(7)]); Ate=np.array([reg(te,range(20),0,60,3,j)[0] for j in range(7)])
def lifted_mask(d): return d['is_success']
def resid(d,C,lag):
    v=d['obs'][:,:,F['joint_vel']].astype(float); a=d['actions'][:,:,:7].astype(float)
    r=np.full(v.shape,np.nan); t=np.arange(lag,499)
    r[:,t+1]=v[:,t+1]-(v[:,t]*C[:,0]+a[:,t-lag]*C[:,1]+C[:,2]); return r
rtr=resid(tr,Atr,0); rte=resid(te,Ate,3)
for n,d,r in (('train',tr,rtr),('target',te,rte)):
    m=d['is_success'].copy(); m[:,1:]&=m[:,:-1]; m[:,0]=False
    print(n,'lifted residual mean',np.nanmean(r[m],0),' std',np.nanstd(r[m],0), 'n',m.sum())
    o=d['obs'][m]; print('   finger qpos lifted mean/std',o[:,F['gripper_qpos']].mean(0),o[:,F['gripper_qpos']].std(0),' g2c mean',o[:,7:10].mean(0),'std',o[:,7:10].std(0), 'a7 mean',d['actions'][m][:,7].mean(),'frac a7<0',(d['actions'][m][:,7]<0).mean())
# finger dynamics: free closing/opening speed vs sign of delayed command
for n,d,lag in (('train',tr,0),('target',te,3)):
    gq=d['obs'][:,:,56]-d['obs'][:,:,57]; a=d['actions'][:,:,7]
    for L in range(0,6):
        x=a[:,0:60]; dy=np.diff(gq,axis=1)
        t=np.arange(L,60); print(n,'lag',L,'corr(a7[t-L], d width)',np.corrcoef(np.sign(a[:,t-L]).ravel(),dy[:,t].ravel())[0,1], end=' | ')
    print()
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
for k in (0,1,2,5,6,9,4,13):
    i=s[k]; oT=To[k]; oR=tr['obs'][i]
    print('seed',i,'succ',te['success'][k])
    for t in list(range(60,200,10))+list(range(200,500,40)):
        print('  t',t,'TGT g2c',np.round(oT[t,7:10]*100,1),'cubez',round(float(oT[t,2])*100,1),'w',round(float(oT[t,56]-oT[t,57])*100,1),'|v|',round(float(np.linalg.norm(oT[t,31:38])),2),'a7',round(float(Ta[k,t,7]),2),
              '| TRN g2c',np.round(oR[t,7:10]*100,1),'cubez',round(float(oR[t,2])*100,1),'w',round(float(oR[t,56]-oR[t,57])*100,1),'|v|',round(float(np.linalg.norm(oR[t,31:38])),2),'a7',round(float(tr['actions'][i,t,7]),2)) if k in (0,2,5,9) else None
```