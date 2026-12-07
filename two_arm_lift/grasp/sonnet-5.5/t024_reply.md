HYPOTHESIS: Robot0's gripper is force-limited in the target environment (fingers about 1.8x slower). The policy times robot0's lift and its approach partly on robot0's finger velocity, so with slower fingers robot0 rises before its fingers have clamped the handle.

The matched-step comparison is mixed. Over steps 1-8, scaling robot0's finger-velocity inputs by k = 1.5-1.8 does bring target actions closer to the training actions (robot0 arm error 0.096 → 0.080). Over steps 1-16 it moves them further away (0.119 → 0.143). The reason is that in the target the fingers are still slowly opening at steps 8-16, after the training fingers have already stopped. The velocity rescale makes that extra motion look larger. So a pure velocity rescale does not make the whole finger trajectory training-like; the effect is time-stretched. What matters for success is the closing window. I will measure, for the first closure of every episode, how far robot0's grip site rises while its fingers are still closing. I will use both the policy's lift intent (original vs A) and the recorded rise and handle-offset change. If training episodes rise only about 1-3 mm during closure while target episodes rise much more, the closing-window lift is the defect to fix. Any candidate should then be judged by how much it shrinks that number.

```python
def closing_windows(d, eps):
    W_=[]
    for e in eps:
        O=d['obs'][e]; A=d['actions'][e]
        gap=O[:,65]-O[:,66]; v=O[:,67]
        # first sustained closure: v<-0.01 for 2 consecutive steps after step 15, gap>0.05 at start
        t0=None
        for t in range(15,480):
            if v[t]<-0.01 and v[t+1]<-0.01 and gap[t]>0.05: t0=t; break
        if t0 is None: continue
        t1=t0
        while t1<499 and (v[t1]<-0.005 or v[t1+1]<-0.005): t1+=1
        W_.append((e,t0,t1))
    return W_
def window_stats(d, eps, Wx_list):
    rows=[]
    for e,t0,t1 in closing_windows(d,eps):
        O=d['obs'][e]
        r=dict(ep=e, t0=t0, dur=t1-t0, gap_end=round(O[t1,65]-O[t1,66],3), rise_mm=round((O[t1,56]-O[t0,56])*1000,1), drel0z_mm=round((O[t1,15]-O[t0,15])*1000,1))
        for nm,Wx in Wx_list:
            l0,l1=lift_intent(policy_act(Wx,O[t0:t1]))
            r['L0sum_'+nm]=round(l0.sum(),1); r['L1sum_'+nm]=round(l1.sum(),1)
        rows.append(r)
    return pd.DataFrame(rows)
ws_tr=window_stats(tr,range(100),[('o',Worig),('A',WA)]); ws_tg=window_stats(tg,range(20),[('o',Worig),('A',WA)]); ws_tg['seed']=seeds[ws_tg.ep]
print(ws_tg.to_string())
print('train medians'); print(ws_tr.median(numeric_only=True).round(2))
print('train 90th pct'); print(ws_tr.quantile(0.9, numeric_only=True).round(2))
```