HYPOTHESIS: A constant 3-step action delay plus a 1.5 times stiffer arm controller (kp about 75) destabilises a policy whose joint feedback is nearly bang-bang (gains up to 115 per rad), turning its one-step chatter into a large slow limit cycle.

The mean gain matrix is well conditioned: all eigenvalues are real or nearly so and negative, from -115 (joint 3/joint 1/joint 7 redundancy and orientation directions) to about -1..-5 (the slow approach direction). It is consistent across phases and states (20-30% variation). In training the lifted-phase actions flip sign on 65-85% of steps, and in the target only on 15-22%, so a period-2 chatter has become a slow oscillation. The existing velocity lead is only 0.05-0.1 s, shorter than the 0.15 s delay. I now work out, for one mode, which gain and lead a 3-step-delayed kp=75 plant can tolerate, and then look at three edit families on the recorded states: (A) a uniform arm-row output gain, (B) a mode-selective output gain, (C) a velocity-based predictor on the inputs, alone and combined. A family is useful if the radius is below 1 at most states and slow modes keep their speed.

```python
def scalar_rho(k,tau,ka=0.0,kp=75,d=3):
    K=np.array([[-k]]);Kv=np.array([[-k*tau]]);Ka=np.array([[-k*ka]])
    g1,h1,g2,h2=plant(kp); N=3+d; S=np.zeros((N,N)); At=np.zeros((1,N)); At[0,0]=-k; At[0,1]=-k*tau-k*ka/.05; At[0,2]=k*ka/.05
    app=np.zeros((1,N)); 
    if d: app[0,2+d]=1
    else: app=At
    S[0]=h1*app; S[0,0]+=1; S[0,1]+=g1; S[1]=h2*app; S[1,1]+=g2; S[2,1]=1
    for j in range(d): S[3+j]=At if j==0 else np.eye(N)[2+j]
    return np.abs(np.linalg.eigvals(S)).max()
ks=[2,5,8,10,12,15,20,25,30,40,60,100]
print('scalar target (kp75,d3); columns k =',ks)
for tau in (0,.05,.1,.15,.2,.25,.3,.4):
    print(' tau',tau,[round(scalar_rho(k,tau),3) for k in ks])
print('scalar with nominal training plant (kp50,d0)')
for tau in (0,.1,.2): print(' tau',tau,[round(scalar_rho(k,tau,0,50,0),3) for k in ks])
# Predictor T: x_pred obs = obs + tau * M(q_ref) v ; test: how well does it predict recorded obs 3 steps ahead
def pred_matrix(oref,include_g2c=True):
    M=obs_tangent(oref,False)
    if not include_g2c: M[7:10]=0
    return M
oref=np.median(tr['obs'][:,70:100].reshape(-1,60),0)
print('oref q',oref[10:17])
for n,d in (('train',tr),('target',te)):
    for t0,t1 in ((10,60),(60,100),(100,300)):
        o=d['obs'][:,t0:t1].reshape(-1,60).astype(float); f=d['obs'][:,t0+3:t1+3].reshape(-1,60).astype(float)
        res=[]
        for tau in (0,.075,.15,.2):
            p=o+tau*(o[:,31:38]@pred_matrix(oref).T); 
            e=(p-f); res.append([np.sqrt((e[:,10:17]**2).mean())*1e3,np.sqrt((e[:,45:48]**2).sum(1).mean())*1e3])
        print(n,t0,t1,'rms pred err (mrad, mm) for tau 0,.075,.15,.2:',np.round(res,2).tolist())
```