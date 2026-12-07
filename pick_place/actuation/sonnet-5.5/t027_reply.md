HYPOTHESIS: the a7 oscillation is a delayed width regulator. The policy servoes finger width with a gain of about +100 per metre in the target states (about 74 per metre in training), and with the 2-step command delay plus the finger's lag that gain is above its stability limit. In training the loop had only one step of delay and was fine.

The finger width changes by about 0.003 m per step per unit a7 at lag 3 in the target (correlation -0.67, against -0.41 at lag 2 and 0.09 at lag 3 in training), consistent with the 2-step delay. With a gain of about 100 per metre and about 0.005-0.006 m of width change per step at full command, the loop gain is around 0.5-0.6 per step, while a delayed integrator loop is only stable below about 0.4-0.45. To check this properly I will identify a second-order finger plant (width rate and width, driven by a7 delayed by 2) from the free-moving finger data, then compute the closed-loop poles of the a7-width loop for several gains. If gains of around 100 per metre are unstable for the target plant (delay 2) and stable for the training plant (delay 0), and halving the gain makes the target loop stable, that supports gripper-gain reduction as a targeted fix.

```python
import numpy as np
# Identify finger plant: width rate wd_t = qvel0 - qvel1 (m/s), width w. Model: wd_{t+1} = rho*wd_t + g*clip(a7_{t-k}) ; w_{t+1} = w_t + c*wd_t (+ d*wd_{t+1})
def fit_finger(O,A,k):
    w=O[:,:,60]-O[:,:,61]; wd=O[:,:,62]-O[:,:,63]
    t=np.arange(10,470)
    free=(w[:,t]>0.045)&(w[:,t]<0.078)&(w[:,t+1]>0.045)&(w[:,t+1]<0.078)
    u=np.clip(A[:,t-k,7],-1,1)
    X=np.stack([wd[:,t][free],u[free]],1); y=wd[:,t+1][free]
    cv,*_=np.linalg.lstsq(X,y,rcond=None); r2=1-((y-X@cv)**2).sum()/((y-y.mean())**2).sum()
    X2=np.stack([wd[:,t][free],wd[:,t+1][free]],1); y2=(w[:,t+1]-w[:,t])[free]
    cw,*_=np.linalg.lstsq(X2,y2,rcond=None)
    return cv,r2,cw
for nm,O,A,ks in [('train',O_trall,A_trall,[0,1,2]),('target',O_tg,A_tg,[0,1,2,3])]:
    for k in ks:
        cv,r2,cw=fit_finger(O,A,k); print(f'{nm} lag {k}: wd_next = {cv[0]:.3f} wd + {cv[1]:+.4f} a7   R2 {r2:.3f}   dw = {cw[0]:.4f} wd + {cw[1]:.4f} wd_next')
cv_tr,_,cw_tr=fit_finger(O_trall,A_trall,0); cv_tg,_,cw_tg=fit_finger(O_tg,A_tg,2)
def grip_loop_radius(Kw,Kv,cv,cw,delay):
    # sign: a7>0 closes (width decreases): wd_{t+1}=rho wd_t + g a7_{t-delay}, with g negative from fit. policy: a7_t = Kw*(w_t-w0) + Kv*(closing speed = -wd_t) ; use actual signs
    rho,g=cv; cwa,cwb=cw
    n=delay+3  # states: w, wd, a7 history (delay+1 entries) -> build explicitly
    # state vector x=[w_t, wd_t, a_{t-1},...,a_{t-delay-1}] ; a_t = Kw w_t - Kv wd_t   (closing speed=-wd_t)
    nS=2+delay+1
    M=np.zeros((nS,nS))
    # a_t expressed
    a_row=np.zeros(nS); a_row[0]=Kw; a_row[1]=-Kv
    # wd_{t+1} = rho wd_t + g*a_{t-delay} ; a_{t-delay} is a_t if delay==0 else history[delay-1]
    wd_next=np.zeros(nS); wd_next[1]=rho
    if delay==0: wd_next+=g*a_row
    else: wd_next[2+delay-1]+=g
    w_next=np.zeros(nS); w_next[0]=1; w_next[1]+=cwa; w_next+=cwb*wd_next
    M[0]=w_next; M[1]=wd_next
    if delay>=0 and nS>2:
        M[2]=a_row
        for i in range(3,nS): M[i,i-1]=1
    ev=np.linalg.eigvals(M); k=np.argmax(abs(ev)); return abs(ev[k]), np.angle(ev[k])
print('gripper width loop spectral radius (a7 gain Kw per m on width; Kv per m/s closing speed = -3.3 typical):')
for Kw in [150,100,74,50,35,25,15]:
    rt=grip_loop_radius(Kw,-3.3,cv_tg,cw_tg,2); rr=grip_loop_radius(Kw,1.4,cv_tr,cw_tr,0)
    print(f' Kw={Kw:4d}: TARGET plant (delay 2) rho={rt[0]:.2f} (period {2*np.pi/abs(rt[1]) if abs(rt[1])>1e-3 else np.inf:.1f})   TRAIN plant (delay 0) rho={rr[0]:.2f}')
```