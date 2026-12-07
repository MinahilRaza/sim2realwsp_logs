HYPOTHESIS: in marginal contacts the policy keeps running its approach routine (open fingers, push on) rather than clamping the engaged lever; the target's lower friction makes such marginal contacts and in-grasp lever slides more frequent; a readout-level gate built from the network's engaged-phase representation can add the missing clamping.

Only one h1 unit is cleanly selective for engagement, so I'll use a population direction instead: v = mean h1 in turn/pull states minus mean h1 in fist/opening states (a difference of means, not an optimisation). I'll check how all phases project onto v in both environments — fist, opening window, early turn, turn, pull, hold, the stuck states, and crucially the sliding segments right after contact (target ep 14 t=55–110, train ep 11 t=50–110) where clamping would have saved the episode. The gate is usable if those sliding/engaged states project clearly above the fist/opening states.

```python
m_eng=m_turn|m_pull
v=H1[m_eng].mean(0)-H1[m_fist|m_open].mean(0); v/=np.linalg.norm(v)
def proj(Hm): return Hm@v
def H1_of(O): return policy_forward(W,O.reshape(-1,64))[4]
H1tg=H1_of(tg['obs']).reshape(20,500,256)
dtg=np.linalg.norm(tg['obs'][:,:,10:13],axis=2); hqtg=tg['obs'][:,:,13]; hztg=tg['obs'][:,:,6]; tt20=np.arange(500)[None,:].repeat(20,0)
mt={'fist':tt20<30,'open':(tt20>=30)&(dtg>0.025)&(hqtg<0.05)&(tt20<70),'turn':(hqtg>0.3)&(hqtg<1.3)&(hztg<0.05),'pull':(hztg>0.05)&(hztg<0.3),'hold':hztg>0.3}
print("phase      | train mean  p5  p95 | target mean p5 p95")
for k in ['fist','open','turn','pull','hold']:
    p1=proj(H1[{'fist':m_fist,'open':m_open,'turn':m_turn,'pull':m_pull,'hold':m_hold}[k]]); p2=proj(H1tg[mt[k]])
    print(f"{k:10s} | {p1.mean():+.2f} {np.percentile(p1,5):+.2f} {np.percentile(p1,95):+.2f} | {p2.mean():+.2f} {np.percentile(p2,5):+.2f} {np.percentile(p2,95):+.2f}")
print("stuck train:",proj(H1[m_stuck]).mean().round(2), " early-turn train (hq 0.05-0.3):",proj(H1[(hq>0.05)&(hq<0.3)]).mean().round(2))
for lab_,Hs in [('target ep14 slide t55-110',H1tg[14,55:110]),('target ep5 t50-130',H1tg[5,50:130]),('train ep11 slide t50-110',H1[11,50:110]),('train ep14 t50-80 (clamped)',H1[14,50:80]),('target ep14 t45-55',H1tg[14,45:55]),('train ep14 t45-55',H1[14,45:55])]:
    p=proj(Hs); print(f"{lab_:30s} proj mean {p.mean():+.2f} min {p.min():+.2f} max {p.max():+.2f}")
print("W2[7]·v =",W['W2'][7]@v)
```