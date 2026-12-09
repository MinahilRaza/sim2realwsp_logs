HYPOTHESIS: The main cause is the target controller's ±0.15 per-component velocity cap together with the real Spot's slower actuation (vy lag 0.5 s), acting on a strongly self-latching policy. Latched pushes are released only at learned observation boundaries, so they overrun the goal yaw in the target. Systematic input differences (halved velocity readings, level body, lower sh1, box tilt) might also shift these release boundaries.

The mocap poses lag the measured body velocity by only about 2 steps (0.04 s), so observation latency is minor next to the actuation lag. To test whether the target releases latched pushes at different yaw errors than training, I will detect "latch release" events in both environments: segments where the raw lateral command keeps one sign with |a_vy| > 2 for at least 1 s and then flips sign. At each flip I will record the yaw error e and the goal distance, keeping only events with the box within 0.4 m of the goal. If target releases happen systematically later (more negative e) than training releases, the release boundary is effectively shifted. My next step would then be to test counterfactually which input difference shifts it. If the release points match, the overshoot comes from what happens after release (lag).

```python
def releases(A_, O_, lens, dt=0.02):
    ev=[]
    start=0
    for k,n in enumerate(lens):
        a=A_[start:start+n,1]; o=O_[start:start+n]; start+=n
        s=np.sign(a); big=np.abs(a)>2
        i=0
        while i<n:
            if big[i]:
                j=i
                while j<n and s[j]==s[i]: j+=1
                if (j-i)*dt>=1.0 and j<n and big[i:j].mean()>0.8:
                    e=np.rad2deg(np.arctan2(o[j,44],o[j,45])); gd=np.hypot(o[j,31],o[j,32])
                    e0=np.rad2deg(np.arctan2(o[i,44],o[i,45]))
                    ev.append((k, s[i], e0, e, gd, (j-i)*dt))
                i=j
            else: i+=1
    return pd.DataFrame(ev, columns=['k','sign','e_start','e_release','gd_release','dur'])
ltr=[int(x) for x in tr['length']]; ltg=[int(x) for x in tg['length']]
Rtr=releases(Atr,Otr,ltr); Rtg=releases(Atg,Otg,ltg,0.0209)
for lab,R in [('train',Rtr),('target',Rtg)]:
    Rn=R[R.gd_release<0.4]
    print(lab,'n events',len(R),' near-goal',len(Rn))
    for sg in [-1,1]:
        r=Rn[Rn.sign==sg]
        if len(r): print('   sign %+d: n=%d  e_start median %.1f  e_release pct 10/50/90 %s   dur median %.1f s'%(sg,len(r), r.e_start.median(), np.percentile(r.e_release,[10,50,90]).round(1), r.dur.median()))
```