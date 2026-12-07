HYPOTHESIS: The target cube is about 3× heavier. The policy's lift/hold commands carry payload compensation sized for the light cube, and it may squeeze with only part of the available gripper force (a7 mean ≈ 0.4-0.75 during holds). Heavy cubes therefore stall, slip, or rotate out of marginal grasps.

The sign-integration gripper model is wrong for this setup: the fingers reach full opening within ~10 steps of a7 = −1, so a7 appears to set the finger target directly (target ≈ 0.02 − 0.02·a7 per finger, approached with a first-order lag). In that case grip force while holding depends on the magnitude of a7, not just its sign. The policy's average a7 of 0.4-0.75 during holds would give well under the maximum squeeze, which was ample for the light cube but may not be for a 3× heavier one. I will fit the direct-mapping model on free finger motion. If it holds, I will look at how finger penetration into the cube (finger position vs a7 while holding) varies with a7, as a proxy for squeeze force. A good free-motion fit plus a clear dependence of finger closure on a7 during holds would make "grip harder when holding a heavy cube" a physically justified second edit.

```python
# free-phase finger model: q1[t+1]-q1[t] = k*(tgt(a7_t)-q1[t]) with tgt = 0.02-0.02*a7 ; also q2 mirror
rows=[];ys=[]
for i in range(100):
    q1=Otr[i,:,56]; a7=Atr[i,:,7]; d=np.linalg.norm(Otr[i,:,7:10],axis=1); w=Otr[i,:,56]-Otr[i,:,57]
    m=np.where((d[:-1]>0.06))[0]
    rows.append(np.stack([0.02-0.02*a7[m]-q1[m], np.ones(len(m))],1)); ys.append(q1[m+1]-q1[m])
Xf=np.concatenate(rows); yf=np.concatenate(ys); cf,_,_,_=lstsq(Xf,yf,rcond=None)
print('free model k=%.3f bias=%.5f R2=%.3f'%(cf[0],cf[1],1-np.var(yf-Xf@cf)/np.var(yf)))
# alternative: target = 0.04*(1-a7)/2 clipped? same thing. check residual vs a7 magnitude
res=yf-Xf@cf; 
for lo,hi in [(-1,-0.5),(-0.5,0),(0,0.5),(0.5,1.01)]:
    mm=(0.02-Xf[:,0]-0.0)  # placeholder
# hold: finger closure vs a7 (lagged mean of a7 over last 3 steps)
for nm,O,A,n in [('train',Otr,Atr,100),('target',Otg,Atg,20)]:
    W_=[];A_=[]
    for i in range(n):
        m=np.where((O[i,:,2]>0.845))[0]; m=m[m>=203]
        if len(m)<50: continue
        w=O[i,m,56]-O[i,m,57]; a=(A[i,m-1,7]+A[i,m-2,7]+A[i,m-3,7])/3
        W_.append(w-w.mean()); A_.append(a-a.mean())
    W_=np.concatenate(W_);A_=np.concatenate(A_)
    print(nm,'hold: within-episode slope dw/da7_avg3 = %.5f m per unit a7, corr %.2f'%(np.polyfit(A_,W_,1)[0], np.corrcoef(A_,W_)[0,1]))
```