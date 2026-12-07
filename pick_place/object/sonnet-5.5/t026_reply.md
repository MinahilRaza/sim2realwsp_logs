HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor). The policy's close is anticipatory: the gripper output hovers just below 0 during the approach and crosses it mid-dive, assuming the carton top at the training height. The hand stops ~3 cm below the actual top (contact), and that stop produces a strong close signal. In the target the anticipatory close finishes before the hand reaches the lower top, so the fingers catch the gable.

The layer-1 decomposition shows the anticipatory onset is diffuse and weak: the gripper pre-activation goes from a median -0.35 to only +0.16 (no dominant unit), while the contact or stop event raises it to a median 2.82 through a clear set of units (59, 49, 132, 150, 121, 115, …). In target seeds 0 and 8, the successful second close happened where the hand was physically stopped at z ≈ 0.89-0.895, about 3 cm below the 12.4 cm carton's top. That is the same depth below the top at which training hands stop (≈ 0.93 vs top 0.962). So "close on contact" is the carton-height-invariant part of the policy, and "close in anticipation" is the part calibrated to the old carton. Before designing an edit that suppresses the anticipatory close but keeps the contact close, carry hold and release, I'll measure the gripper pre-activation distribution in each phase of the training episodes: approach, dive/onset, contact stop, lift/carry hold, release around place, and after release. That tells me which separation margins are available.

```python
def phase_masks(ob, ph, e):
    # returns dict of step-index arrays for phases in an episode
    g = preout(ob[e])[:,7]
    t0 = onset_step(ob,e); 
    if t0<0: return None
    ts_ = stop_step(ob,e,t0)
    p = ph[e]
    lift = np.where(p[:,2])[0]; carry=np.where(p[:,3])[0]; place=np.where(p[:,4])[0]
    out={'approach':np.arange(max(30,t0-20),t0-2), 'onset':np.arange(t0,t0+3), 'stop':np.arange(ts_,ts_+3) if ts_>0 else np.array([],int),
         'lift':lift[:20], 'carry':carry, 'place_first':place[:1]}
    if len(place):
        tp=place[0]; out['pre_release']=np.arange(max(tp-8,0),tp-2); out['release']=np.arange(tp-2,tp+2); out['after']=np.arange(tp+5,min(tp+60,500))
    return out,g
agg={}
for e in range(100):
    r = phase_masks(otr, tr['phases'], e)
    if r is None: continue
    m,g = r
    for k,v in m.items():
        agg.setdefault(k,[]).append(g[v])
for k,v in agg.items():
    v=np.concatenate(v)
    if len(v): print(f'{k:12s} n={len(v):5d} g_pre p5 {np.percentile(v,5):6.2f} p25 {np.percentile(v,25):6.2f} med {np.median(v):6.2f} p75 {np.percentile(v,75):6.2f} p95 {np.percentile(v,95):6.2f}')
```