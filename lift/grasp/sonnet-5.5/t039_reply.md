HYPOTHESIS: the gated hold-off delays the first close only when the hand is still high, and is silent in every hold and lift state.

The gate is on in 91% of steps 0-50 and 72% of steps 50-100 (open fingers, hand far or high), almost never afterwards (about 2%, regrasp phases), and exactly zero in all lifted states. Outside the gate the actions differ from the original by 0.017 on average (the ablation of the two reused units) and active states have a7 about 0.36 lower. Now the key offline check: the closing-time replay with the actual edited network, for the 100 training and 20 target episodes. Expected: no delay when the hand is already low at the original closing, a delay of a few steps when it is high, and a clear drop in the share of closings that start more than 15 mm too high.

```python
def replay_close(Wc, d, E, tmax=16):
    out=[]
    for e in range(E):
        a=d['actions'][e]; o=d['obs'][e]
        tc=first_close(a[:,7])
        ts=np.arange(tc-14, tc+tmax); ob_=o[ts].copy()
        ob_[:,56]=0.0399; ob_[:,57]=-0.0400; ob_[:,58]=0.0; ob_[:,59]=0.0
        r_old=policy_forward(Wd, ob_)[-1][:,7]; r_new=policy_forward(Wc, ob_)[-1][:,7]
        gz=o[ts,9]*1000
        m=ts>=tc-3
        def first_pos(r):
            return (np.argmax((r>0)&m) if ((r>0)&m).any() else -1)
        i_old=first_pos(r_old); i_new=first_pos(r_new)
        out.append((tc, ts[i_old] if i_old>=0 else -1, ts[i_new] if i_new>=0 else -1, gz[i_old] if i_old>=0 else np.nan, gz[i_new] if i_new>=0 else np.nan))
    return np.array(out)
for name,d,E in [('train',tr,100),('target',tg,20)]:
    R_=replay_close(cand,d,E)
    found=R_[:,2]>=0
    delay=R_[:,2]-R_[:,1]
    print(name,'closing found %d/%d ; delay mean %.1f median %.0f max %.0f ; g2c_z at first close: old %.1f -> new %.1f mm ; share <-15mm: %.2f -> %.2f ; share<-10mm: %.2f -> %.2f'%(
        found.sum(),E,delay[found].mean(),np.median(delay[found]),delay[found].max(),np.nanmean(R_[:,3]),np.nanmean(R_[:,4]),(R_[:,3]<-15).mean(),(R_[:,4]<-15).mean(),(R_[:,3]<-10).mean(),(R_[:,4]<-10).mean()))
    if name=='train':
        lowz = R_[:,3]>-3
        print('   episodes whose old close was already low (>-3mm): n=%d, mean delay %.2f'%(lowz.sum(), delay[lowz].mean()))
        hz = R_[:,3]<-20
        print('   episodes whose old close was >20mm high: n=%d, mean delay %.1f, new g2c_z mean %.1f'%(hz.sum(), delay[hz].mean(), np.nanmean(R_[hz,4])))
R_tg=replay_close(cand,tg,20)
print('target per-episode: ep | old close z(mm) -> new | delay | succ'); 
for e in range(20): print(e, R_tg[e,3].round(1), '->', R_tg[e,4].round(1), '|', int(R_tg[e,2]-R_tg[e,1]), '|', int(tg['success'][e]))
```