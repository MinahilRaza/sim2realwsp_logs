HYPOTHESIS: A 3-step (150 ms) action delay plus a 1.22 times stronger arm response destabilise the policy's feedback loop (a limit cycle near 1.3 Hz). The training policy's feedback gains are simply too high to be applied 150 ms late, and this is what makes the grasp and lift fail.

The linear model confirms it. The linearised closed loop (plant coefficients from the data, K from finite differences with consistent observations) has spectral radius about 1.00 (approach) and 0.95 (hold) with the training plant and delay 0. With the target plant and delay 3 it is 1.17 and 1.19 at every state (unstable). Delay alone (training gains) already gives 1.13 to 1.15, and the gain increase adds a little, so the delay is the main cause and the gain is secondary. Edit idea A (what the policy anticipates): write a forward predictor into W0. The policy then acts on the state predicted 150 ms ahead, x_pos + T * velocity, for joint_pos, cos/sin, eef_pos, gtc and quaternions via the fitted Jacobians. Edit B (how strongly it acts): scale the arm rows of W2/b2 by 1/1.22 to restore the per-unit response. I will now build both and evaluate their spectral radii at recorded states, including a few strengths T. The check is whether the edits reduce max|eig| below 1 while leaving the training plant (delay 0) stable.

```python
om=np.array(NORM['obs_mean']).ravel(); ov=np.array(NORM['obs_var']).ravel(); eps0=float(np.array(NORM['epsilon']).ravel()[0]); sd=np.sqrt(ov+eps0)
q_mean=tr['obs'][:,:,10:17].reshape(-1,7).mean(0)
def Lmat(T,Tg=0.15,use_cos=True):
    L=np.zeros((60,60))
    for j in range(7):
        L[10+j,31+j]+=T
        if use_cos:
            L[17+j,31+j]+=-np.sin(q_mean[j])*T; L[24+j,31+j]+=np.cos(q_mean[j])*T
        for i in range(3): L[45+i,31+j]+=J[i,j]*T; L[7+i,31+j]-=J[i,j]*T
        for i in range(4): L[48+i,31+j]+=Jq[i,j]*T; L[52+i,31+j]+=Jqs[i,j]*T
    L[56,58]+=Tg; L[57,59]+=Tg
    return L
def edit(T,s,Tg=0.15):
    D=np.diag(sd); Di=np.diag(1/sd); L=Lmat(T,Tg)
    M=np.eye(60)+Di@L@D
    W=dict(P); W['W0']=P['W0']@M; W['b0']=P['b0']+P['W0']@(Di@(L@om))
    W2=P['W2'].copy(); b2=P['b2'].copy(); W2[:7]*=s; b2[:7]*=s; W['W2']=W2; W['b2']=b2
    return W
# sanity: edit(0,1) ~ original
R=tg['obs'][:,::50].reshape(-1,60); print('identity check', np.abs(policy_act(edit(0,1,0),R)-policy_act(P,R)).max())
chk=policy_forward(edit(0.15,1.0),tr['obs'][0][:5])[0]; 
for (T,s,Tg) in [(0,1,0),(0.15,1,0.15),(0.1,1,0.1),(0.2,1,0.2),(0,1/1.22,0),(0,0.6,0),(0.15,1/1.22,0.15),(0.15,0.6,0.15),(0.15,0.4,0.15)]:
    W=edit(T,s,Tg); row=[]
    for nm,ob in sets.items():
        ob=ob[:40]
        r3,_,_=specs(W,ob,ctg,3); r0,_,_=specs(W,ob,ctr,0); row+=[nm.split()[0]+(' d3 %.3f'%np.median(r3)),'d0 %.3f'%np.median(r0)]
    print('T',T,'s',round(s,2),'Tg',Tg,row)
```

Then I'll validate more carefully.