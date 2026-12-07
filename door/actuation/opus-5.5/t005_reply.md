HYPOTHESIS: The target environment applies each action with a delay of about 2 control steps (~100 ms), possibly with extra smoothing, so the policy's closed-loop corrections arrive late. That slows reaching and turning and destabilizes the handle-turn/pull phase.

The lag kernel in training peaks at lags 0–1 (≈0.05 rad per unit action, as specified). In the target it is near zero at lags 0–1 and peaks at lags 2–3, which looks like a 2-step shift of the training kernel with a somewhat longer tail. To separate a pure delay from a low-pass filter or slower dynamics, I'll fit the training dynamics model (dq_t from v_t and a_t) and apply it to the target with candidate "effective actions": a_{t-d} for d=0..4, and an exponential moving average of actions with several α. The model with the lowest residual in free-space and contact phases identifies the mechanism. A pure delay should fit about as well as the training model fits training.

```python
def build(D,E,t0,t1,j,act):
    O=D['obs']; ys=[];Xs=[]
    for t in range(t0,t1):
        ys.append(O[:E,t+1,14+j]-O[:E,t,14+j]); Xs.append(np.stack([act[:E,t,j], O[:E,t,35+j]*0.05],1))
    return np.concatenate(Xs), np.concatenate(ys)
def shift(A,d):
    B=np.zeros_like(A); 
    if d==0: return A.copy()
    B[:,d:]=A[:,:-d]; return B
def ema(A,alpha):
    B=np.zeros_like(A); prev=np.zeros_like(A[:,0])
    for t in range(A.shape[1]):
        prev = alpha*A[:,t]+(1-alpha)*prev; B[:,t]=prev
    return B
J=[0,1,3,4,5]
coef={}
for j in J:
    X,y=build(tr,20,5,60,j,tr['actions']); c,_,_,_=np.linalg.lstsq(X,y,rcond=None); coef[j]=c
def r2_model(D,act,ranges=((5,60),)):
    out=[]
    for j in J:
        Xs=[];ys=[]
        for (a,b) in ranges:
            X,y=build(D,20,a,b,j,act); Xs.append(X); ys.append(y)
        X=np.concatenate(Xs); y=np.concatenate(ys)
        p=X@coef[j]; out.append(1-((y-p)**2).sum()/((y-y.mean())**2).sum())
    return np.round(out,3)
print('train self-fit', r2_model(tr,tr['actions']))
A=tg['actions']
for d in range(5): print('delay',d, r2_model(tg,shift(A,d)), r2_model(tg,shift(A,d),((100,200),)))
for al in [0.7,0.5,0.35,0.25]: print('ema',al, r2_model(tg,ema(A,al)), r2_model(tg,ema(A,al),((100,200),)))
print('train window 100-200', r2_model(tr,tr['actions'],((100,200),)))
```