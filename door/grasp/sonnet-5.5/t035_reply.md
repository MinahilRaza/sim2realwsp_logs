HYPOTHESIS: unchanged, but the unit-scaling variant has collateral effects: the turned-lever units also read q2 and the hinge, and amplifying them leaves a7 about 0.1–0.25 lower during the lever turn. That would delay the squeeze, the opposite of what I want. A gate that depends only on the lever angle is cleaner.

Before building anything I want a stronger test of the dose-response, because everything rests on it. I'll regress the finger yield (peak q1 in t_h..t_h+40 minus q1 at t_h) on the mean gripper command in the 20 steps around turn completion, controlling for q1 at t_h, in training (n = 94) and the target (n = 17) separately, and predict the yield at c = 1.

```python
import numpy.linalg as la
def yield_feats(O,C,S,eps,w0=-10,w1=10):
    rows=[]
    for i in eps:
        t=S[i,1]
        if t<12 or t+45>=500: continue
        rows.append((i,C[i,t+w0:t+w1].mean(),C[i,t+w0:t+w1].min(),O[i,t,60],O[i,t:t+40,60].max()-O[i,t,60],O[i,t+10:t+40,60].mean()-O[i,t,60]))
    return pd.DataFrame(rows,columns=['ep','c_mean','c_min','q1_t','ymax','ymean'])
def ols_fit(df,ycol,xcols):
    X=np.c_[np.ones(len(df)),df[xcols].values]; y=df[ycol].values
    b,res,rk,sv=la.lstsq(X,y,rcond=None); r=y-X@b; s2=(r**2).sum()/(len(y)-X.shape[1]); cov=s2*la.inv(X.T@X); se=np.sqrt(np.diag(cov))
    return b,se,1-(r**2).sum()/((y-y.mean())**2).sum()
for nm,(O,C,S,eps) in {'train':(O_tr,C15_tr,S_tr,range(100)),'target':(O_tg,C15_tg,S_tg,range(20))}.items():
    D=yield_feats(O,C,S,eps)
    for ycol in ['ymean','ymax']:
        b,se,r2=ols_fit(D,ycol,['c_mean','q1_t'])
        print(f"{nm:6s} n={len(D)} {ycol}: b_c={b[1]:+.4f}±{se[1]:.4f} (t={b[1]/se[1]:+.1f}), b_q1t={b[2]:+.3f}±{se[2]:.3f}, int={b[0]:+.4f}, R2={r2:.2f} | pred at c=1,q1_t=0.022: {b[0]+b[1]*1+b[2]*0.022:+.4f}, at c=0.6: {b[0]+b[1]*0.6+b[2]*0.022:+.4f}")
    print("   c_mean range:",D.c_mean.min().round(2),D.c_mean.max().round(2)," mean",D.c_mean.mean().round(2))
# pooled with env dummy
Dt=yield_feats(O_tr,C15_tr,S_tr,range(100)); Dt['env']=0
Dg=yield_feats(O_tg,C15_tg,S_tg,range(20)); Dg['env']=1
Dp=pd.concat([Dt,Dg])
b,se,r2=ols_fit(Dp,'ymean',['c_mean','q1_t','env']); print("pooled ymean: b_c=%.4f±%.4f b_env=%.4f±%.4f R2=%.2f"%(b[1],se[1],b[3],se[3],r2))
b,se,r2=ols_fit(Dp,'ymax',['c_mean','q1_t','env']); print("pooled ymax: b_c=%.4f±%.4f b_env=%.4f±%.4f R2=%.2f"%(b[1],se[1],b[3],se[3],r2))
```