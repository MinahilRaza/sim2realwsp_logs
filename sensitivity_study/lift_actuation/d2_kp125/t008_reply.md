HYPOTHESIS: a 2-step action delay (plus a ~1.25x stiffer joint controller) turns the policy's already high-gain feedback loop, which chatters with period 2 in training, into slow period 8–11 limit cycles with much larger excursions; these make the gripper close early, shove the cube, and hold the hand open for 2–5 steps in a row during the hold (1 step in training), so the cube slips.

This was confirmed. Training shows period-2 chatter from t≈40 on (autocorrelation at lag 1 is −0.98), while the target shows period about 8 on joints 0, 2, 5 and about 11 on joints 4 and 6. Gripper-open runs in the hold last at most 2 steps in training (mean 1.0) but up to 5 in the target (mean 2.5). The repair should restore phase margin: let the network anticipate (feed forward the state by the delay, using the observed velocity and acceleration), and account for the higher actuator gain in its output. To quantify this I will build, from data only, the kinematic maps (d geometry fields / d joint angle), the response model including the acceleration field, and the effective total gains of the policy with respect to joint position, velocity and acceleration. I will then do an eigenvalue analysis at delay 0 and delay 2. Expectation: the linear loop is oscillatory at delay 0 near period 2 and unstable at delay 2 near period 8.

```python
# which frame / sign is gripper_to_cube
o=O[:,70]; print('g2c',o[:3,7:10],'eef-cube',(o[:,45:48]-o[:,0:3])[:3])
# response model incl. acceleration field and position increment, target & train, per joint (scalar, pooled windows)
def respfit(ob,ac,lag,t0,t1):
    q,v,c=ob[:,:,10:17],ob[:,:,31:38],ob[:,:,38:45]; out={}
    for j in range(7):
        ts=np.arange(max(t0,lag),t1)
        X=np.stack([v[:,ts,j].ravel(),ac[:,ts-lag,j].ravel(),np.ones(ob.shape[0]*len(ts))],1)
        yv=v[:,ts+1,j].ravel(); yq=(q[:,ts+1,j]-q[:,ts,j]).ravel(); ya=c[:,ts+1,j].ravel()
        out[j]=[np.linalg.lstsq(X,y,rcond=None)[0] for y in (yv,yq,ya)]
    return out
rt=respfit(tr['obs'],tr['actions'],0,5,40); rg=respfit(T,At,2,5,60)
for nm,r in [('train',rt),('target',rg)]:
    print(nm); 
    for j in range(7): print('  j',j,'v+:',r[j][0],' dq:',r[j][1],' acc+:',r[j][2])
# infer the action that has just acted from (v,acc): a(t-1-lag) ~ alpha*v(t)+beta*acc(t)
for nm,ob,ac,lag in [('train',tr['obs'],tr['actions'],0),('target',T,At,2)]:
    for j in range(7):
        ts=np.arange(lag+1,60)
        X=np.stack([ob[:,ts,31+j].ravel(),ob[:,ts,38+j].ravel(),np.ones(ob.shape[0]*len(ts))],1); y=ac[:,ts-1-lag,j].ravel()
        b=np.linalg.lstsq(X,y,rcond=None)[0]; print(nm,'j',j,'alpha,beta,off',b,'R2',1-((y-X@b)**2).sum()/((y-y.mean())**2).sum())
# kinematic map d(field)/dq by one-step differences, approach near the cube (cube still) 
geo=np.r_[7:10,17:31,45:56]
def kin(ob,t0,t1,still=True):
    dq=np.diff(ob[:,t0:t1,10:17],axis=1).reshape(-1,7); dg=np.diff(ob[:,t0:t1],axis=1).reshape(-1,60)
    dc=np.abs(np.diff(ob[:,t0:t1,:3],axis=1)).max(2).ravel(); m=dc<1e-4 if still else np.ones(len(dc),bool)
    M=np.linalg.lstsq(dq[m],dg[m],rcond=None)[0].T   # 60x7
    R=dg[m]-dq[m]@M.T; r2=1-(R**2).sum(0)/np.maximum((dg[m]**2).sum(0),1e-20)
    return M,r2
M_pre,r2=kin(tr['obs'],55,85); print('kin r2 pregrasp g2c',r2[7:10],'eef',r2[45:48],'quat',r2[48:56],'sin/cos min',r2[17:31].min())
print('dEef/dq\n',M_pre[45:48]); print('dg2c/dq\n',M_pre[7:10])
```