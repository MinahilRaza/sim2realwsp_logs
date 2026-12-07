HYPOTHESIS: The target handle resists turning more than the training handle, so with similar arm effort the handle lags and stalls, and the policy's own arm commands in the turn and pull phases are too weak to push through.

Run 12 showed the reach-phase outputs are identical in both environments, while turn and pull outputs in the target are only 60% and 35% of the training level. The difference is spread over many hidden units, so a localized unit edit looks unlikely. I now want to know whether the handle lags because the arm itself slows down under resistance, or because the arm moves normally while the handle slips behind. I'll compare joint velocities, actions and handle rate in the h=0.5-1.0 window, and fit a small linear model of handle rate on action and angle, as a model of the data only and not of the weights.

```python
def window_stats(O, A, eps, lo=0.5, hi=1.0, tmax=260):
    V=[];DH=[];AA=[];HH=[]
    for e in eps:
        h=O[e,:tmax,13]
        for t in range(1,tmax-1):
            if lo<=h[t]<hi:
                V.append(O[e,t+1,35:42]); DH.append(O[e,t+1,13]-O[e,t,13]); AA.append(A[e,t,:7]); HH.append(h[t])
    return np.array(V),np.array(DH),np.array(AA),np.array(HH)
Vt,DHt,At,Ht = window_stats(O_tg,A_tg,range(20))
Vr,DHr,Ar,Hr = window_stats(O_tr,A_tr,succ_tr)
print('n target',len(DHt),' train',len(DHr))
print('mean joint vel TR',Vr.mean(0).round(3),' TG',Vt.mean(0).round(3))
print('mean |vel| TR %.3f TG %.3f'%(np.abs(Vr).mean(),np.abs(Vt).mean()))
print('mean action TR',Ar.mean(0).round(2),' TG',At.mean(0).round(2))
print('mean dh TR %.4f TG %.4f'%(DHr.mean(),DHt.mean()))
from numpy.linalg import lstsq
def fit(X,y):
    X1=np.c_[X,np.ones(len(X))]; b=lstsq(X1,y,rcond=None)[0]; r=y-X1@b; return b, 1-r.var()/y.var()
for nm,(A_,H_,D_,V_) in {'TR':(Ar,Hr,DHr,Vr),'TG':(At,Ht,DHt,Vt)}.items():
    b,r2=fit(np.c_[A_[:,[0,1,3,5]],H_],D_); print(nm,'dh~a0,a1,a3,a5,h,1 coefs',b.round(4),'R2 %.2f'%r2)
    b,r2=fit(np.c_[V_[:,[0,1,3,5]],H_],D_); print(nm,'dh~v0,v1,v3,v5,h,1 coefs',b.round(4),'R2 %.2f'%r2)
```