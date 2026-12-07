HYPOTHESIS: A 3-step (150 ms) action delay plus a 1.22 times stronger arm response destabilise the policy's feedback loop (a limit cycle near 1.3 Hz). The destabilising gain comes mainly from position feedback; the predictor (velocity lead) makes it worse, so gain reduction is the main cure.

The grid shows that the position gain fq drives the radius most: fq=1 with fv=0 still gives 1.11, while reducing both to 0.5 gives about 1.00 (hold 1.017, approach 1.001). The output scaling s=0.4 gives 1.009 and 0.999, and s=0.3 is stable (0.985, 0.998) with the training plant stable too. A correct predictor also has to account for the plant: with v decaying by 0.4 per step, the 3-step free displacement is about 0.05 rad per (rad/s), not 0.15, and the predicted velocity is near 0.06 v. So the proper predictor is a lead T of about 0.05 plus strong attenuation of the velocity input (fv 0.06 or so), which is a different change from what I tested. I will now compute these free-response numbers from the fitted plant (no tuning) and evaluate the spectral radius for this predictor at a few gain levels, to compare it honestly with plain gain reduction.

```python
C=ctg.mean(0); cv=C[3]; cqv=C[2]
# free 3-step response of q,v to initial v: q shift and v decay
v=1.0;q=0.0
for _ in range(3): q+=cqv*v; v*=cv
print('3-step free response: q shift per v',round(q,4),'v_remaining',round(v,4),'plant dq/dv',round(cqv,4),'dv/dv',round(cv,4))
Tpred=q; fv_pred=v
def editFV(T,fv,s,cols=range(31,38)):
    D=np.diag(sd);Di=np.diag(1/sd)
    L=np.zeros((60,60))
    for j in range(7):
        L[31+j,31+j]=fv-1.0
        L[10+j,31+j]+=T; L[17+j,31+j]+=-np.sin(q_mean[j])*T; L[24+j,31+j]+=np.cos(q_mean[j])*T
        for i in range(3): L[45+i,31+j]+=J[i,j]*T; L[7+i,31+j]-=J[i,j]*T
        for i in range(4): L[48+i,31+j]+=Jq[i,j]*T; L[52+i,31+j]+=Jqs[i,j]*T
    M=np.eye(60)+Di@L@D
    W=dict(P); W['W0']=P['W0']@M; W['b0']=P['b0']+P['W0']@(Di@(L@om))
    W2=P['W2'].copy(); b2=P['b2'].copy(); W2[:7]*=s; b2[:7]*=s; W['W2']=W2; W['b2']=b2
    return W
print('identity check',np.abs(policy_act(editFV(0,1,1),R)-policy_act(P,R)).max())
tab=[]
for nm,(T,fv) in {'predictor T,fv derived':(Tpred,fv_pred),'plain':(0,1.0),'fv only':(0,fv_pred)}.items():
    for s in (1.0,0.6,0.45):
        W=editFV(T,fv,s); row=dict(kind=nm,s=s)
        for lab,ob,C_,d in (('hold d3',obH,ctg,3),('app d3',obA,ctg,3),('hold d0',obH,ctr,0),('app d0',obA,ctr,0)):
            row[lab]=round(float(np.median(specs(W,ob,C_,d)[0])),3)
        tab.append(row)
print(pd.DataFrame(tab).to_string())
```