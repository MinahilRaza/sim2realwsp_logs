HYPOTHESIS: the edit is on where it matters. The gate is high (0.87-1.0) in all episodes where a cube is truly held, including the shaky ones (1, 10, 15), and low only in the stalled episodes (2, 16, 18), where nothing is held and no compensation is wanted. The mean delivered extra lift is +4.1 mm/step.

The remaining weakness is the fingertip stall, which is about 20% of target episodes. Before I give up on it, I want to know why the hand arrives with a 1.4-1.6 cm lateral offset in those episodes. If the offset is simply inherited from the initial lateral offset because the policy's lateral convergence is slow, it may be reducible by a principled change in how the lateral error is read. If the policy deliberately aims at an offset that depends on the cube pose, amplifying the reading is a dead end. I'll regress the lateral offset at the crossing height against the initial offsets and the signed cube yaw, using all 100 training and 20 target episodes.

```python
import numpy as np, pandas as pd
np.set_printoptions(linewidth=250, precision=4, suppress=True)
rows=[]
for nm,o,n in [('tr',o_tr,100),('tg',o_tg,20)]:
    for e in range(n):
        r=crossing_info(o,e)
        if r is None: continue
        yaw=yaw_from_quat(o[e,0,3:7]); yaw90=((yaw+np.pi/4)%(np.pi/2))-np.pi/4   # signed, in [-45,45] deg
        rows.append(dict(env=nm,ep=e,y_cross=r['gy'],x_cross=r['gx'],y0=o[e,0,8],x0=o[e,0,7],cy=o[e,0,1],cx=o[e,0,0],yaw=np.degrees(yaw90),
                         j0=o[e,0,10], t=r['t'], y60=o[e,60,8]))
Dr=pd.DataFrame(rows)
for env in ['tr','tg']:
    d=Dr[Dr.env==env]
    X=np.c_[d.y0, d.yaw/45, d.x0, np.ones(len(d))]
    c,res,_,_=np.linalg.lstsq(X,d.y_cross,rcond=None)
    pred=X@c; r2=1-((d.y_cross-pred)**2).sum()/((d.y_cross-d.y_cross.mean())**2).sum()
    print(env,'y_cross ~ %.3f*y0 + %.4f*(yaw/45deg) + %.3f*x0 + %.4f ; R2=%.2f ; sd(y_cross)=%.4f ; sd(y0)=%.4f'%(c[0],c[1],c[2],c[3],r2,d.y_cross.std(),d.y0.std()))
    print('   corr(y_cross,y0)=%.2f corr(y_cross,yaw)=%.2f corr(y_cross,y60)=%.2f'%(np.corrcoef(d.y_cross,d.y0)[0,1],np.corrcoef(d.y_cross,d.yaw)[0,1],np.corrcoef(d.y_cross,d.y60)[0,1]))
d=Dr[Dr.env=='tg'].set_index('ep')
print(d.loc[[2,6,16,18],['y0','y60','y_cross','yaw','x0']].round(4))
print('y0 distribution target mean %.4f sd %.4f ; train mean %.4f sd %.4f'%(Dr[Dr.env=="tg"].y0.mean(),Dr[Dr.env=="tg"].y0.std(),Dr[Dr.env=="tr"].y0.mean(),Dr[Dr.env=="tr"].y0.std()))
# lateral convergence speed: |y| at t=0,40,60,80,100 mean over train
for t in (0,20,40,60,80,100):
    print('t=%3d mean|g2c y| train %.4f target %.4f'%(t, np.abs(o_tr[:,t,8]).mean(), np.abs(o_tg[:,t,8]).mean()))
```