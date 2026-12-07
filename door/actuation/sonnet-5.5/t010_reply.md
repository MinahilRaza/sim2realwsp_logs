HYPOTHESIS: the target has (1) a 2-step action delay and (2) a weaker arm response, either a lower controller stiffness (kp roughly 0.6x) or a smaller action scale; together they make the policy's pushes late and weak, so it stalls on the handle.

Inverting the exact controller model shows that the arm receives zero command for two steps, then an effective command of -0.64, -0.71, -0.73 ... converging to about -0.76 for a constant policy output of -1. A pure scale would give a constant ratio (0.64 at the first step and also at the asymptote), which is not what we see. A lower kp would give a smaller first-step response (it scales with kp, 0.64) and a smaller asymptote (it scales roughly with sqrt(kp), about 0.8), which fits much better. I'll test this by simulating the one-step model on free-space target data over a grid of (kp, scale, damping ratio) with delay 2. This is a model of the environment, not of the policy weights.

```python
def step_model_g(v0, delta, kp, zeta=1.0, dt=0.05):
    # general damped 2nd order step: q''=kp*(g-q)-kd q', kd=2*zeta*sqrt(kp), state x=q-g
    w=np.sqrt(kp); x0=-delta
    if abs(zeta-1)<1e-9:
        E=np.exp(-w*dt); x1=(x0+(v0+w*x0)*dt)*E
    else:
        wd = w*np.sqrt(zeta**2-1+0j); s=zeta*w
        lam1=-s+wd; lam2=-s-wd
        # x(t)=c1 e^{lam1 t}+c2 e^{lam2 t}
        c1=(v0-lam2*x0)/(lam1-lam2); c2=x0-c1
        x1=(c1*np.exp(lam1*dt)+c2*np.exp(lam2*dt)).real
    return x1-x0
def r2_model(O,A,delay,kp,scale,zeta=1.0,T0=0,T1=40,joints=(0,1,5)):
    q=O[:,:,jp]; v=O[:,:,jv]; tot=0; sse=0; sst=0
    for j in joints:
        for t in range(T0,T1):
            u = A[:,t-delay,j]*0.05*scale if t-delay>=0 else np.zeros(A.shape[0])
            pred=step_model_g(v[:,t,j],u,kp,zeta); obs=q[:,t+1,j]-q[:,t,j]
            sse+=((obs-pred)**2).sum(); sst+=(obs**2).sum()
    return 1-sse/sst
best=[]
for kp in [20,25,30,35,40,50]:
    row=[]
    for sc in [0.6,0.7,0.8,0.9,1.0,1.1]:
        row.append(r2_model(O_tg,A_tg,2,kp,sc))
    print('kp',kp, np.round(row,4))
print('scales: 0.6..1.1')
print('train sanity (delay0, kp50, s1):', round(r2_model(O_tr,A_tr,0,50,1.0),4))
for z in [0.7,1.0,1.3,1.6]:
    print('zeta',z,[round(r2_model(O_tg,A_tg,2,kp,1.0,z),4) for kp in [25,30,35,40,50]])
```