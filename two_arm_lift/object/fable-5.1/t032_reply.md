HYPOTHESIS: the target pot is ~20% larger (rim/handles 2.8 cm higher, 1.4 cm further out); the policy's descent is a saturated open-loop shoulder swing that ends only near/at the bar, so with the raised rim the fingertips reach rim/handle-top level ~12 steps earlier than in training (median inward offset 50 mm vs 14 mm in training when crossing bar+20 mm) and the downward push wedges the arm on the loop/rim.

The crossing statistics give a usable metric: in successful training approaches the eef is a median 14 mm (90th pct 55 mm) inward of the bar when it reaches bar+20 mm, whereas in the target it is a median ~50 mm with most cases >40 mm. I will now use the surrogate to score two fundamentally different edits on all 20 target initial states and 30 training initial states: (A) raising the lateral servo gain by scaling the g2h-xy input columns of W0 (×1.5, 2, 3), and (B) slowing the descent by scaling the shoulder output rows/biases of W2/b2 (×0.5, 0.33, 0.25) so that the swing is no longer saturated. The metrics are the inward/|along| offset and time at the bar+20 mm crossing and whether lateral alignment (|xy|<20 mm) is reached within 45 steps; a good edit should bring the target crossing offsets down to training-like values without degrading the training-env approach.

```python
def edited_weights(kind, s):
    Wn = {n: load_original(n).copy() for n in NAMES}
    if kind=='lat':
        for c in [13,14,16,17]: Wn['W0'][:,c]*=s
    elif kind=='shoulder':
        for row in [1,9]: Wn['W2'][row]*=s; Wn['b2'][row]*=s
    elif kind=='both':
        for c in [13,14,16,17]: Wn['W0'][:,c]*=s[0]
        for row in [1,9]: Wn['W2'][row]*=s[1]; Wn['b2'][row]*=s[1]
    return Wn
def score_rollout(Wp, o0, T=50):
    Os, As = surrogate_rollout(Wp, o0, T=T)
    out=[]
    for r in (0,1):
        R=np.array([rel_in_handle_frame(Os[t],r) for t in range(T)])
        tt=np.where(R[:,2]<0.020)[0]
        if len(tt): t0=tt[0]; cross=(t0, R[t0,0]*1000, abs(R[t0,1])*1000)
        else: cross=(T, np.nan, np.nan)
        xy=np.linalg.norm(R[:,:2],axis=1); al=np.where(xy<0.020)[0]
        t_align = al[0] if len(al) else T
        out.append((cross[0], cross[1], cross[2], t_align, R[min(t_align,T-1),2]*1000))
    return out
def evaluate(Wp, label):
    res_tg=[]; res_tr=[]
    for k in range(20): res_tg += score_rollout(Wp, O_tg[k,0].astype(np.float64))
    for e in range(0,100,4): res_tr += score_rollout(Wp, O_tr[e,0].astype(np.float64))
    res_tg=np.array(res_tg); res_tr=np.array(res_tr)
    def summ(res):
        nc = np.isnan(res[:,1]).mean()
        return f'cross t med {np.nanmedian(res[:,0]):4.1f}, inward med {np.nanmedian(res[:,1]):5.1f} (90% {np.nanpercentile(res[:,1],90):5.1f}), frac inward>30 {np.nanmean(res[:,1]>30):.2f}, |along| med {np.nanmedian(res[:,2]):4.1f}, no-cross {nc:.2f}, align t med {np.median(res[:,3]):4.1f}, frac aligned<45 {np.mean(res[:,3]<45):.2f}'
    print(f'{label:28s} TARGET: {summ(res_tg)}\n{"":28s} TRAIN : {summ(res_tr)}')
    return res_tg, res_tr
base_tg, base_tr = evaluate(Wd, 'original')
for s in [1.5,2.0,3.0]: evaluate(edited_weights('lat',s), f'lat gain x{s}')
for s in [0.5,0.33,0.25]: evaluate(edited_weights('shoulder',s), f'shoulder out x{s}')
```