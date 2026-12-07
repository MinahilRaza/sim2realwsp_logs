HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions pushes the high-gain feedback directions of the policy into a 10-16 step limit cycle that disturbs the grasp and swings the gripper command open.

Per-joint detuning at Kc=10 (dead-time rule with about 1.6x detuning) with joint 1 at 0.6 has no unstable state at d=3, at 1.3x gain, or at d=4, in any phase including hold. It keeps 55% of the slow approach speed. The gripper's crossing height hardly depends on approach speed (zoff −0.009 at u=1, −0.010 at 0.67, −0.011 at 0.4), and calm hold states command closing (mean 0.95, only 2% negative), so slowing the arm should not cause an early close. These gains came from training states, so next I will recompute them on recorded target states, including the grasp and lift transitions and oscillating states, and on dither-averaged states, to see whether the candidate stays stable off the nominal path. The original should be unstable there and the candidate should not. I will compare with uniform 0.25 and Kc=13.

```python
def gains_at(ob,held): return gains(Wo,ob,held)
def radii(ob,held,M,d):
    Kq,Kv,Ka=gains_at(ob,held); o_=policy_forward(Wo,ob)[5]; r=[]
    for i in range(len(ob)):
        P=M.copy(); P[np.abs(M@o_[i,:7])>1]=0
        ev=np.linalg.eigvals(loopmat(P@Kq[i,:7],P@Kv[i,:7],P@Ka[i,:7],d)); per=np.where(np.abs(np.angle(ev))>1e-3,2*np.pi/np.maximum(np.abs(np.angle(ev)),1e-9),1e9)
        m=per<60; r.append(np.abs(ev[m]).max() if m.any() else 0.)
    return np.array(r)
sets={}
rng=np.random.RandomState(0)
for nm,tsel,heldf in [('tgt 10-60',range(10,60,10),False),('tgt 60-110 (grasp)',range(60,110,7),False),('tgt 150-490',range(150,490,28),False)]:
    sets[nm]=(np.concatenate([oG[:,t] for t in tsel]),False)
hl=np.array([(e,t) for e in range(20) for t in range(120,495,19) if G['is_success'][e,t]]); sets['tgt held']=(oG[hl[:,0],hl[:,1]],True)
tl=np.array([(e,t) for e in range(100) for t in range(tA[e]-6,tA[e]+14,4) if tA[e]>40]); sets['train grasp/lift']=(T['obs'][tl[:,0],tl[:,1]],True)
cl=np.concatenate([calm(e,t,1.,4,t>120) for e in succ for t in (30,60,80)]); sets['train calm reach']=(cl,False)
cl2=np.concatenate([calm(e,t,1.,4,True) for e in succ for t in (150,250,350,450)]); sets['train calm hold']=(cl2,True)
C={'orig':np.eye(7),'pj13':np.diag(Sv(13,1.)),'pj10 j1=.6':np.diag(Sv(10,.6)),'uniform.25':.25*np.eye(7)}
for nm,(ob,h_) in sets.items():
    print('%-20s n=%d'%(nm,len(ob)),' '.join('%s: d3 med %.3f p95 %.3f unst %.2f | d4 unst %.2f ;'%(c,np.median(r:=radii(ob,h_,M,3)),np.percentile(r,95),(r>1.005).mean(),(radii(ob,h_,M,4)>1.005).mean()) for c,M in C.items()))
```