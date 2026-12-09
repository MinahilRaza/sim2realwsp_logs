HYPOTHESIS: The ±0.15 per-axis clip, not the policy's inputs, is the primary cause. It bends the direction of the executed base twist by more than 10° in 58% of target steps (the policy's intended vx/vy/wz proportions are lost whenever components saturate differently). Together with 2-4 times more latency, this sends the robot along paths the policy did not plan, into hand/corner contacts, kicks and yaw overshoots.

Under the current clip, 58% of target steps execute a twist more than 10° off the policy's intended direction. A uniform 0.5 rescale of the three velocity outputs gives 0% distortion by construction: 0.3·clip(0.5·raw) clipped at 0.15 equals exactly half of the intended training command. 0.35 and 0.25 rescales distort 4% and 59% vs intended. So s = 0.5 = 0.15/0.3 is the unique gain that maps the policy's own saturation onto the controller's limit. Before editing I want to know which components the clip inflates, to see what the distortion does physically. For distorted steps I'll compute each component's realized/intended ratio relative to the overall speed reduction, split by task phase (near box or not, close to goal or not). If one component, for example forward vx or sideways vy, is systematically inflated (driving the hand into the box during turns), the "kick" mechanism is explained and the 0.5 rescale is the targeted fix.

```python
r=base_r; it=intended
ang,ok=twist_angle(r,it); dist=ok&(ang>10)
spd_ratio=np.linalg.norm(r,axis=1)/np.maximum(np.linalg.norm(it,axis=1),1e-9)
rel=np.abs(r)/np.maximum(np.abs(it),1e-6)/spd_ratio[:,None]
for nm,m in [('all distorted',dist),('distorted & near',dist&nearall),('distorted & not near',dist&~nearall),('distorted & cm<0.15',dist&(cm_all<0.15))]:
    rr=rel[m]; it_m=np.abs(it[m])
    print(f'{nm:22s} n={m.sum():6d} median rel gain vx,vy,wz={np.round(np.median(rr,0),2)} | which comp most inflated: vx {np.mean(np.argmax(rr,1)==0):.2f} vy {np.mean(np.argmax(rr,1)==1):.2f} wz {np.mean(np.argmax(rr,1)==2):.2f} | mean ang {np.mean(ang[m]):.1f}')
# pattern: typical intended vs realized in distorted steps
sub=np.where(dist)[0][::400]
for i in sub[:12]: print(np.round(it[i],3), '->', np.round(r[i],3), f'{ang[i]:.0f}deg')
```