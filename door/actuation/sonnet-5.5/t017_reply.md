HYPOTHESIS: the target applies commands after a 2-step delay and with lower controller stiffness (kp about 25-32 instead of 50, action scale unchanged), so the policy's sweep is slow and weak and the arm ends up in configurations where its saturated push stalls the handle at about 1.1 rad.

My last print was cut to two decimals and the last formula was wrong, but joint 0 gives kp ≈ 26 with an implied scale of about 1.0, and joint 1 gives kp ≈ 32 with scale 0.93. Joints 2 and 5 are noisy because of coupling and small motions. I'll redo the regression cleanly at four decimals with a bootstrap over episodes for joints 0 and 1 (the clean ones), to get a confidence range on kp and scale, so that the gain compensation I choose is not tuned to one number.

```python
np.set_printoptions(linewidth=220, suppress=True, precision=4)
def reg_AB2(O,A_,delay,j,T1=45,eps=None):
    q=O[:,:,jp]; v=O[:,:,jv]
    eps = np.arange(O.shape[0]) if eps is None else eps
    X=[];y=[]
    for t in range(0,T1):
        u = A_[eps,t-delay,j]*0.05 if t-delay>=0 else np.zeros(len(eps))
        X.append(np.stack([v[eps,t,j],-u],1)); y.append(q[eps,t+1,j]-q[eps,t,j])   # x0=-u
    X=np.concatenate(X); y=np.concatenate(y)
    return np.linalg.lstsq(X,y,rcond=None)[0]   # [A,B]
def kp_scale(AB):
    A_,B_=AB; w=-np.log(A_/dt)/dt; kp=w**2
    Bth=np.exp(-w*dt)*(1+w*dt)-1
    return kp, B_/Bth
rng=np.random.default_rng(0)
for j in [0,1]:
    ab_tr=reg_AB2(O_tr,A_tr,0,j); 
    ab_tg=reg_AB2(O_tg,A_tg,2,j)
    print('joint',j,'TRAIN AB',ab_tr,'-> kp,scale',np.round(kp_scale(ab_tr),3))
    print('joint',j,'TARGET AB',ab_tg,'-> kp,scale',np.round(kp_scale(ab_tg),3))
    bs=[]
    for b in range(200):
        eps=rng.integers(0,20,20); bs.append(kp_scale(reg_AB2(O_tg,A_tg,2,j,eps=eps)))
    bs=np.array(bs); print('   bootstrap target kp mean/std',bs[:,0].mean().round(2),bs[:,0].std().round(2),' scale',bs[:,1].mean().round(3),bs[:,1].std().round(3))
# delay check with same regression: residual rms for delays 1,2,3 (joint 0,1)
for d in [1,2,3]:
    tot=0
    for j in [0,1]:
        q=O_tg[:,:,jp]; v=O_tg[:,:,jv]; ab=reg_AB2(O_tg,A_tg,d,j)
        sse=0;n=0
        for t in range(0,45):
            u=A_tg[:,t-d,j]*0.05 if t-d>=0 else np.zeros(20)
            p=ab[0]*v[:,t,j]-ab[1]*u; o=q[:,t+1,j]-q[:,t,j]; sse+=((o-p)**2).sum(); n+=20
        tot+=np.sqrt(sse/n)*1e3
    print('delay',d,'rms mrad joint0+1:',round(tot,4))
```