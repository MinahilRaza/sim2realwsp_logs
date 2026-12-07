HYPOTHESIS: The target environment delays every action by about 3 control steps, possibly with other actuation changes; the fitted lag-3 gain is about 20% higher than in training (0.0031 versus 0.0025), which a pure integer delay does not explain, and the hypothesis still needs to account for it.

The lag-3 model explains the target motion well (R2 0.98-1.0), and the target arm moves with about 1.5 times higher joint velocity and much less steady lifting: 10 of 20 target episodes first lift the cube early but then lose it, with far fewer lifted steps (0 to 393 versus 350 to 410 in training). The fitted lag-3 gain differs from the training gain, so either the delay is fractional (an action mixes two adjacent steps) or the gains changed. I will test this with a multi-lag regression (a at lags 2 to 5 together) and with the exact displacement of the first moving step: under a pure 3-step delay, the target step-4 displacement equals the training step-1 displacement for the same first action. Then I will check the gripper delay and the early phase of one failing episode.

```python
def multilag(d,eps,j,Ks):
    o=d['obs'][eps];a=d['actions'][eps];T=o.shape[1];K=max(Ks)
    q=o[:,:,10+j];v=o[:,:,31+j]
    y=(q[:,K+1:]-q[:,K:-1]).ravel()
    X=np.stack([a[:,K-k:T-1-k,j].ravel() for k in Ks]+[v[:,K:-1].ravel()],1)
    c,_,_,_=np.linalg.lstsq(X,y,rcond=None); r2=1-((X@c-y)**2).sum()/((y-y.mean())**2).sum()
    return np.round(np.append(c,r2),4)
print('cols: a[t-2],a[t-3],a[t-4],a[t-5], v, R2')
for j in range(7): print('target joint',j,multilag(tg,range(20),j,[2,3,4,5]))
for j in (0,1,3): print('train joint',j,multilag(tr,idx,j,[0,1]))
# first-moving step displacement, matched first action
dtr=tr['obs'][idx,1,10:17]-tr['obs'][idx,0,10:17]; dtg=tg['obs'][:,4,10:17]-tg['obs'][:,3,10:17]
print('train step1 disp mean',np.round(dtr.mean(0),5)); print('target step4 disp mean',np.round(dtg.mean(0),5))
print('ratio',np.round(dtg.mean(0)/dtr.mean(0),3))
# action used in target: a[0]; is target policy action at t=0 equal to train
print('a0 equal',np.abs(tg['actions'][:,0]-tr['actions'][idx,0]).max())
# gripper: when does opening start / close start
g=lambda d,e: d['obs'][e,:,56]-d['obs'][e,:,57]
e=0;s=idx[e]; print('train opening first 8',np.round(g(tr,s)[:8],4)); print('target opening first 12',np.round(g(tg,e)[:12],4)); print('target a7 first 12',np.round(tg['actions'][e,:12,7],2),'train a7',np.round(tr['actions'][s,:8,7],2))
```