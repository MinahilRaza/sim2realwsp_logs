HYPOTHESIS: the policy's joint_acc pathway is a negative "efference-copy" feedback on its own previous command. In training it has lag 1, so it only produces a period-2 dither that the arm cannot follow, because the plant low-passes it. In the target, acc reflects commands 3+ steps old (delay 2 plus plant lag). The same negative feedback then oscillates at period ~6–8 steps, which the arm does follow, producing the slow, large wobbles in the wrist joints (joint-velocity std 0.05 vs 0.03) that disturb the grasp.

Evidence so far: training hold-phase actions are dominated by period 2 (power fraction up to 0.69), while in the target period 2 vanishes and slow oscillations at 7–14 steps appear. To test the mechanism I'll compute the acc pathway's contribution to the action, Δa = a(original) − a(acc set to its mean), on recorded states, and check whether Δa is negatively correlated with a[t-1] in training and with a[t-3] in the target, and what its spectrum looks like.

```python
def acc_contrib(O):
    E,T,_=O.shape; flat=O.reshape(-1,60)
    a0=act(Wd,flat); o2=flat.copy(); o2[:,38:45]=mu[38:45]; a1=act(Wd,o2)
    return (a0-a1).reshape(E,T,8), a0.reshape(E,T,8)
dA_tr,a_tr_net=acc_contrib(O_tr[:100]); dA_tg,a_tg_net=acc_contrib(O_tg)
print("check network out ~ recorded actions (clipped):",np.abs(np.clip(a_tg_net,-1,1)-A_tg).max())
def corr_lag(dA,A,k,t0=150,joints=range(7)):
    cs=[]
    for j in joints:
        x=dA[:,t0:,j].ravel(); y=A[:,t0-k:500-k,j].ravel(); cs.append(np.corrcoef(x,y)[0,1])
    return np.array(cs)
for k in (0,1,2,3,4,5):
    print(f"lag {k}: corr(dA_j[t], a_j[t-k]) train {corr_lag(dA_tr,A_tr[:100],k).round(2)}  target {corr_lag(dA_tg,A_tg,k).round(2)}")
print("std of acc-pathway contribution (hold phase t>=150): train",dA_tr[:,150:,:7].std((0,1)).round(2),"target",dA_tg[:,150:,:7].std((0,1)).round(2))
# spectrum of the acc-pathway contribution in target hold phase
def spec_of(x):
    x=x[:,150:]; x=x-x.mean(1,keepdims=True); P=(np.abs(np.fft.rfft(x,axis=1))**2).mean(0); f=np.fft.rfftfreq(x.shape[1]); return f,P
for j in (2,4,6):
    f,P=spec_of(dA_tg[:,:,j]); idx=np.argsort(P[1:])[::-1][:3]+1
    print("target joint",j,"acc-contribution top periods",[(round(1/f[i],1),round(P[i]/P.sum(),2)) for i in idx])
    f,P=spec_of(dA_tr[:,:,j]); idx=np.argsort(P[1:])[::-1][:3]+1
    print("train  joint",j,"acc-contribution top periods",[(round(1/f[i],1),round(P[i]/P.sum(),2)) for i in idx])
```