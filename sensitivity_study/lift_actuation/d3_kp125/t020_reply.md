HYPOTHESIS: A 3-step action delay plus a 1.22 times stronger arm response turn the policy's high-gain feedback into a limit cycle. The gripper integrates sign(a7) at 0.2 per step, so runs of 4 or more negative a7 signs (which the delayed loop produces and the training loop does not) take the closing command toward 0 and release the cube. Feedback through joint velocity and acceleration, which are 150 ms stale, feeds both loops.

The prediction of the last run came out as stated. While the cube is grasped, training has 0 of 6202 negative a7 runs of length 4 or more (longest 3), the target has 33% of 222 (longest 9), and failures have more (46% of 22, a small count) with the reconstructed command below 0.2 on 14% of grasped steps versus 3% in successes. The counterfactual attenuation is not a clean win, though. Velocity alone cuts target a7<0 from 23% to 8%, but acceleration alone does nothing for the target (24%, with longer runs), and "both" leaves 1.74 runs per 100 steps of which half are still 4 or longer (49 runs). That counterfactual is open loop on recorded oscillating states, so it cannot show whether the runs vanish once the oscillation is gone. The attenuation also changes 17 to 18% of a7 signs near the cube on training states, which is a real cost that I have to look at before adopting it.

Two checks before I pick anything. First, the static field: with vel and acc columns at 0.06 the arm should still move toward the cube and lift. I test the cosine of the arm action with the original by phase on training states, and whether the static action at hold states is centred on zero with a7 positive, since the chatter may have been doing useful averaging. Second, the gain margin: for each state I scale the pre-clip loop gain of the linear model and find the factor where the radius crosses 1 plus 1e-3, with the vel/acc columns intact and attenuated. I choose s by the standard 6 dB rule, half the critical gain for the 10th percentile state, stated here before seeing the numbers, so the choice does not come from picking a best row in a table. If the attenuated version has a clearly larger gain margin, it earns its place; if not, I keep the simpler scaling.

```python
def closed_gain(Kq,Kv,Ka,C,AC,d,g): return np.abs(np.linalg.eigvals(closed3(g*Kq,g*Kv,g*Ka,C,AC,d))).max()
gs=np.array([1.0,0.85,0.7,0.6,0.5,0.42,0.35,0.3,0.25,0.2,0.15,0.1])
def crit(W,ob,C,AC,d):
    Kq,Kv,Ka=gainK3(W,ob,raw=True); out=[]
    for i in range(len(ob)):
        r=np.array([closed_gain(Kq[i],Kv[i],Ka[i],C,AC,d,g) for g in gs]); ok=r<=1.001
        # largest g such that all smaller g are stable too
        k_=[j for j in range(len(gs)) if ok[j:].all()]; out.append(gs[k_[0]] if k_ else 0.0)
    return np.array(out)
rng=np.random.default_rng(0)
def pick(d,eps,f,n=80):
    X=np.concatenate([d['obs'][e][f(d['obs'][e])] for e in eps]); return X[rng.choice(len(X),n,replace=False)].astype(float)
fa_=lambda o: np.linalg.norm(o[:,7:10],axis=1)>0.06
fn_=lambda o: (np.linalg.norm(o[:,7:10],axis=1)<=0.06)&~held(o)
SS={'train far':pick(tr,range(100),fa_),'train near':pick(tr,range(100),fn_),'train held':pick(tr,range(100),held),'target far':pick(tg,range(20),fa_),'target near':pick(tg,range(20),fn_),'target held':pick(tg,range(20),held)}
print('critical gain factor on the TARGET plant (d=3): median, 10th pct, frac of states <=0.2 | on TRAIN plant (d=0) median, 10th pct')
for lab,W in (('original cols',P),('vel+acc x0.06',colW(0.06,0.06)),('vel x0.06',colW(0.06,1))):
    allc=[]
    for nm,ob in SS.items():
        c=crit(W,ob,ctg,acc_tg,3); c0=crit(W,ob,ctr,acc_tr,0); allc.append(c)
        print(lab,nm,'|',np.round(np.median(c),2),np.round(np.percentile(c,10),2),np.round((c<=0.2).mean(),2),'|',np.round(np.median(c0),2),np.round(np.percentile(c0,10),2))
    allc=np.concatenate(allc); print('   ALL states: 10th pct critical gain',round(float(np.percentile(allc,10)),3),'median',round(float(np.median(allc)),3),'-> 6 dB rule s =',round(float(np.percentile(allc,10))/2,3))
print('STATIC FIELD (training states): attenuated vs original raw arm action')
W=colW(0.06,0.06); o=tr['obs'].reshape(-1,60); dd=np.linalg.norm(o[:,7:10],axis=1); gp=o[:,56]-o[:,57]
H=np.concatenate([held(tr['obs'][e]) for e in range(100)]); sub=np.arange(0,len(o),7)
A0=raw(P,o[sub]); A1=raw(W,o[sub]); 
ph={'far >0.1':dd[sub]>0.1,'mid .04-.1':(dd[sub]>0.04)&(dd[sub]<=0.1),'near, gripper open':(dd[sub]<=0.04)&(gp[sub]>0.06),'held, z<0.84':H[sub]&(o[sub,2]<0.84),'held, z>0.84':H[sub]&(o[sub,2]>0.84)}
for nm,m in ph.items():
    c=(A0[m,:7]*A1[m,:7]).sum(1)/np.linalg.norm(A0[m,:7],axis=1)/np.linalg.norm(A1[m,:7],axis=1)
    print(nm,'n',int(m.sum()),'cos median',np.round(np.median(c),3),'10th pct',np.round(np.percentile(c,10),3),'mean eef-velocity dir (J a) orig',np.round((np.clip(A0[m,:7],-1,1)@J.T).mean(0),3),'att',np.round((np.clip(A1[m,:7],-1,1)@J.T).mean(0),3),'a7 mean orig/att',np.round(A0[m,7].mean(),2),np.round(A1[m,7].mean(),2),'a7<0',np.round((A0[m,7]<0).mean(),2),np.round((A1[m,7]<0).mean(),2))
```