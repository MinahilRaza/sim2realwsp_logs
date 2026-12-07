HYPOTHESIS: A pure constant 3-step (0.15 s) action delay turns the policy's high joint-feedback gains (Kq about 10-100 per rad) into an unstable loop, with a 10-16 step limit cycle that disturbs both grasp and hold.

The linear loop agrees with this. At d=3 the dominant modes have radius 1.1-1.28 and periods of 9-16 steps. The measured oscillation periods in the target are 13-17 steps on the high-gain joints 0, 2, 4 and 6. In training the same gains give only a harmless 2-step dither. The loop gain per step (0.0081·Kq, up to 0.8) far exceeds what 3 steps of delay plus actuator lag tolerate, about 0.3. Before designing edits I need to see how the limit cycle causes failures in each phase, so I will look at grasp and gripper behaviour, held height, and drops. If drops happen during large eef oscillation, or the gripper command chatters, the delay explains the failures. If not, there is a further cause to find.

```python
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def show(o,a,e,ts):
    for t in ts:
        print(' t%3d eef-cube (%.3f %.3f %.3f) eefz %.3f cubez %.3f width %.3f ag %.2f  preclip-g'%(t,*o[e,t,7:10],o[e,t,47],o[e,t,2],o[e,t,56]-o[e,t,57],a[e,t,7]))
for e in [0]:
    print('TRAIN seed',sg[e]); show(oT,aT,e,list(range(50,130,6))+[150,200,300,400,499])
for e in [1,3,5,9]:
    print('TARGET seed',sg[e],G['success'][e]); show(oG,aG,e,list(range(60,150,9))+list(range(150,500,35)))
# held-phase stats
def holdstats(o,a,s):
    z=o[:,:,2];lift=s.astype(bool)
    w_=(o[:,:,56]-o[:,:,57])
    print(' eefz held med %.3f p5 %.3f p95 %.3f; cubez med %.3f p5 %.3f; offset eef-cube z med %.3f; std of eefz (per ep, 10-step detrended) %.4f; gripper act mean %.2f frac<0 %.3f'%(np.median(o[:,:,47][lift]),*np.percentile(o[:,:,47][lift],[5,95]),np.median(z[lift]),np.percentile(z[lift],5),np.median(o[:,:,9][lift]),np.std(o[:,10:,47][lift[:,10:]]-o[:,:-10,47][lift[:,10:]]),a[:,:,7][lift].mean(),(a[:,:,7][lift]<0).mean()))
print('T all');holdstats(T['obs'],T['actions'],T['is_success']);print('G');holdstats(oG,aG,G['is_success'])
print('train final cube z: ',np.sort(T['obs'][:,-1,2])[:15].round(3)); f=np.where(T['success']==0)[0]; print('train fails',f,'final z',T['obs'][f,-1,2].round(3),'eef z',T['obs'][f,-1,47].round(3),'nlift',T['is_success'][f].sum(1))
# oscillation of eef around release events in target
ev=[(e,t) for e in range(20) for t in range(5,498) if G['is_success'][e,t]==1 and G['is_success'][e,t+1]==0]; print('target drop events',len(ev), 'train drop events',sum(((T['is_success'][:,:-1]==1)&(T['is_success'][:,1:]==0)).sum(1)))
print('mean gripper action over 8 steps before drops',np.mean([aG[e,max(0,t-8):t,7].mean() for e,t in ev]).round(2),'joint speed before drops',np.mean([np.linalg.norm(oG[e,t-8:t,JV],axis=1).mean() for e,t in ev if t>8]).round(3))
```