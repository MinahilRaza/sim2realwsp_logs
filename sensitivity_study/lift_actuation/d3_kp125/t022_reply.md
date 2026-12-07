HYPOTHESIS: A 3-step action delay plus a 1.22 times stronger arm response destabilise one part of the policy's feedback, the lateral/yaw joints 0, 2, 4, 6. That limit cycle also lengthens the negative runs of the sign-integrating gripper command and so loses the cube. The vertical-plane joints 1, 3, 5 have enough margin and should be touched much less.

Run 20 localises the instability. Power in the 0.5 to 2.5 Hz band is 26.7, 34.6, 33.4 and 30.8 times training in joints 0, 2, 4, 6, and 0.9, 1.8 and 4.4 times in joints 1, 3, 5. With the other rows zeroed, the lateral group has a critical gain of 0.42 to 0.70 (10th percentile 0.35) and the vertical group 1.0 (10th percentile 0.85); the lateral row is the same as "all" in every set. The 6 dB rule, which I fixed before seeing any of this and now apply per group, gives s_lat = 0.175 and s_sag = 0.425. Fixing the held-state perturbation moved the training held critical gain from 0.35 to 0.42, so the conclusion survived, though the assumption that the held cube rotates with the hand is only partly supported (R2 0.15, 0.77, 0.54). The static-hold estimate replaces the wrong one from run 16: the equilibrium sits 4 mm lower (10-90%: 0.5 to 5.9 mm), from a mean of 0.863 and a threshold of 0.84, and a7 at zero velocity is +0.98 with no negative states.

Now a candidate that follows from the rule, with the checks fixed before I run them. I compare three row-scaling candidates on the combined 7x7 loop: A uniform 0.175, B 0.175 lateral and 0.425 vertical, C 0.175 lateral and 1/1.22 vertical. They must (1) be stable (radius at most 1.001) on at least 95% of states in each set on the target plant, and still 90% at delay 4 and at 1.2 times the target gain, (2) be no less stable than the original on the training plant, (3) have a 95th percentile time to lift below 350 steps. The extra risk of B and C is that the lateral motion gets slow relative to the descent, so the fingers arrive before y and yaw are aligned. I check it by the slowest lateral closed-loop time constants against the estimated descent time, and by when training episodes are laterally aligned. If B passes and A fails on time or C fails on margin, I save B.

```python
def rowscale(sl,ss):
    W={k:v.copy() for k,v in P.items()}; S=np.ones(8); S[LAT]=sl; S[SAG]=ss
    W['W2']=(P['W2']*S[:,None]).astype(P['W2'].dtype); W['b2']=(P['b2']*S).astype(P['b2'].dtype); return W
def stab(W,ob,C,AC,d,g=1.0):
    Kq,Kv,Ka=K_raw(W,ob); return np.array([np.abs(np.linalg.eigvals(closed3(g*Kq[i],g*Kv[i],g*Ka[i],C,AC,d))).max() for i in range(len(ob))])
print('original on training plant, frac stable:',{n_:round(float((stab(P,ob,ctr,acc_tr,0)<=1.001).mean()),2) for n_,ob in SS.items()})
print('original on target plant, frac stable:',{n_:round(float((stab(P,ob,ctg,acc_tg,3)<=1.001).mean()),2) for n_,ob in SS.items()})
cands={'A (0.175,0.175)':(0.175,0.175),'B (0.175,0.425)':(0.175,0.425),'C (0.175,0.82)':(0.175,0.82)}
for lab,(sl,ss) in cands.items():
    W=rowscale(sl,ss); print(lab,'time to lift est median/95th',tlift(sl,ss))
    for nm,ob in SS.items():
        r3=stab(W,ob,ctg,acc_tg,3); r4=stab(W,ob,ctg,acc_tg,4); r2=stab(W,ob,ctg,acc_tg,2); rg=stab(W,ob,ctg,acc_tg,3,1.2); r0=stab(W,ob,ctr,acc_tr,0)
        print('   ',nm,'stable frac d3',round(float((r3<=1.001).mean()),2),'d4',round(float((r4<=1.001).mean()),2),'d2',round(float((r2<=1.001).mean()),2),'gain x1.2',round(float((rg<=1.001).mean()),2),'| train d0',round(float((r0<=1.001).mean()),2),'| median radius d3',round(float(np.median(r3)),3))
# slow lateral modes: time constants (steps) of the closed lateral loop on approach states, B vs original training loop
def modes(W,ob,C,AC,d):
    Kq,Kv,Ka=K_raw(W,ob); out=[]
    for i in range(len(ob)):
        S=np.zeros((7,7)); S[LAT,LAT]=1; Ms=closed3(S@Kq[i],S@Kv[i],S@Ka[i],C,AC,d); w=np.abs(np.linalg.eigvals(Ms)); w=w[(w<0.9995)&(w>0.3)]; out.append(np.sort(-1/np.log(w))[::-1][:4])
    return np.array([np.pad(x,(0,4-len(x)),constant_values=np.nan) for x in out])
ap=SS['train far']; W=rowscale(0.175,0.425)
print('slowest lateral time constants (steps): B on target',np.round(np.nanmedian(modes(W,ap,ctg,acc_tg,3),0),1),'original on training',np.round(np.nanmedian(modes(P,ap,ctr,acc_tr,0),0),1))
# when are training episodes aligned? lateral y error and step of first |gtc_xy| small vs step of first lift; successful episodes
al=[];
for e in range(100):
    o=tr['obs'][e]; t1=int(np.argmax(tr['is_success'][e])) if tr['success'][e] else None
    if t1: t2=int(np.argmax(np.abs(o[:,8])<0.004)); al.append((t2,t1,abs(o[0,8]),abs(o[t1,8])))
al=np.array(al,float); print('train: first step |gtc_y|<4mm (median,90th)',np.median(al[:,0]),np.percentile(al[:,0],90),'first lift',np.median(al[:,1]),'initial |y|',np.round(np.median(al[:,2]),3),'|y| at lift',np.round(np.median(al[:,3]),4))
# gripper sign unchanged
d_=np.abs(policy_act(W,tr['obs'].reshape(-1,60)[::50])[:,7]-policy_act(P,tr['obs'].reshape(-1,60)[::50])[:,7]).max(); print('a7 unchanged by row scaling (max diff):',d_)
```