Run 12 gives two results. In reach the policy's outputs are the same in both environments (|a| 0.70 against 0.67, same saturation), so free-space behaviour is unaffected. In the turn and pull phases the target outputs are only about 60% and 35% of the training level (turn: joints 0, 1, 3 at 0.56, 0.84, 0.21 against 0.77, 1.2, 0.82). The difference is spread over many units (the top 12 units carry only 18% of it), so there is no single "push" unit to edit. Before choosing an edit I want to know whether the handle lags because the arm itself moves slower under resistance, or because the arm moves at normal speed while the handle slips behind. So I'll compare joint velocities and handle rate directly in the h=0.5-1.0 window in both environments, and fit a small data model of handle rate against arm action and angle.

```python
def window_stats(O, A, eps, lo=0.5, hi=1.0, tmax=260):
    V=[];DH=[];AA=[];HH=[];T=[]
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
# data models: dh ~ beta.a + c  (ridge-free OLS; model of the data only)
from numpy.linalg import lstsq
def fit(X,y):
    X1=np.c_[X,np.ones(len(X))]; b=lstsq(X1,y,rcond=None)[0]; r=y-X1@b; return b, 1-r.var()/y.var()
for nm,(A_,H_,D_,V_) in {'TR':(Ar,Hr,DHr,Vr),'TG':(At,Ht,DHt,Vt)}.items():
    b,r2=fit(np.c_[A_[:,[0,1,3,5]],H_],D_); print(nm,'dh~a0,a1,a3,a5,h coefs',b.round(4),'R2 %.2f'%r2)
    b,r2=fit(np.c_[V_[:,[0,1,3,5]],H_],D_); print(nm,'dh~v0,v1,v3,v5,h coefs',b.round(4),'R2 %.2f'%r2)
```