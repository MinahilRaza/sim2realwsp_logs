HYPOTHESIS: the pinch is still building when the pull load arrives. The gripper command integrates sign(a7) and the policy only turns a7 reliably positive after the turn completes, so at the moment the lever hits its stop and the load starts, the command is not yet saturated and the fingers are only half squeezing. A grip that is about 10–20% weaker, started from that state, loses to the load; the finger then yields to its limit.

The stalled episodes are blocked at first contact (the hand stays at h2e_x ≈ +0.028, 2 cm too low and 3 cm off in y) and keep pushing. That is an approach failure that appears equally in both environments, so I'll leave it alone. For the grip timeline, I'll calibrate the sign-integrator speed on free-air data, then compute the implied gripper command c(t) around the turn-complete event for training and target. The question is how far from saturated it is when the load starts.

```python
# calibrate integrator speed: free-air phase (t<40), width vs c, per speed
def calib(O,A,speeds,T=40):
    w=(O[:,:T,60]-O[:,:T,61])
    out={}
    for s in speeds:
        C=np.array([integrator(A[i,:,7],s)[:T] for i in range(O.shape[0])])
        # lagged: finger responds to previous c; use c shifted by 1
        X=C[:,:-1].ravel(); Y=w[:,1:].ravel()
        out[s]=np.corrcoef(X,Y)[0,1]
    return out
sp=[0.05,0.1,0.15,0.2,0.3,0.5,1.0]
print("train corr(width,c) by speed:",{k:round(v,3) for k,v in calib(O_tr,A_tr,sp).items()})
print("target corr:",{k:round(v,3) for k,v in calib(O_tg,A_tg,sp).items()})
# c around t_h for speed 0.2 and 0.1
offs=np.arange(-30,41,10)
for s in [0.1,0.2]:
    Ctr=np.array([integrator(A_tr[i,:,7],s) for i in range(100)]); Ctg=np.array([integrator(A_tg[i,:,7],s) for i in range(20)])
    def cat(C,S,eps): return np.array([C[i,S[i,1]+offs] for i in eps if S[i,1]>=30 and S[i,1]+40<500]).mean(0)
    print("speed",s,"offsets",offs); print(" c train",cat(Ctr,S_tr,range(100)).round(2)); print(" c target",cat(Ctg,S_tg,range(20)).round(2))
# also: width and q1 vs offset
def cat2(O,S,eps,f): return np.array([f(O)[i,S[i,1]+offs] for i in eps if S[i,1]>=30 and S[i,1]+40<500]).mean(0)
print(" width train",cat2(O_tr,S_tr,range(100),lambda O:O[:,:,60]-O[:,:,61]).round(3)); print(" width target",cat2(O_tg,S_tg,range(20),lambda O:O[:,:,60]-O[:,:,61]).round(3))
print(" a7 train",cat2(A_tr,S_tr,range(100),lambda A:A[:,:,7]).round(2)); print(" a7 target",cat2(A_tg,S_tg,range(20),lambda A:A[:,:,7]).round(2))
```