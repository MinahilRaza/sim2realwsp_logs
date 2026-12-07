HYPOTHESIS: The target handle resists turning and its reaction pushes the eef off the lever; the policy's push is additionally gated by a spurious finger-opening cue (fingers closed ↔ "approach, don't push"), so when the fingers close during the target turn the push drops, which speeds the slide-off and stall below the latch-release angle.

Perceiving the fingers as always open (E1) restores most of the push on target turn states (0.47→1.06; early turn 0.55→0.99, the regime in which the 4 target successes operated with push ≈1.1), but it is too invasive: the network also uses finger position as a clock for the approach (reach-phase arm actions change by 0.35 and a7 becomes "close" 94–100% of the time, so the real fingers would never open). The better route is physical: keep the real fingers open while the eef is near the handle so the network's own perception sees open fingers, and leave the approach (close-then-open sequence before contact) untouched. I now analyse the a7 output pathway: which h1 units drive a7, how phase-selective they are (approach vs near-handle vs door-open) in both environments, so I can pick units active only near the handle and shift their W2[7,·] weights to make a7 negative there; I also check how fast finger position responds to a7 so I can predict the resulting finger state.

```python
# phases over all training + target data
def phases(O):
    d=np.linalg.norm(O[...,10:13],axis=-1); T=np.arange(O.shape[1])[None,:]
    return {'approach':(d>0.06)&(O[...,6]<0.3), 'near':(d<=0.06)&(O[...,6]<0.3)&(O[...,13]<1.3), 'release':(d<=0.06)&(O[...,6]<0.3)&(O[...,13]>=1.3), 'open':O[...,6]>=0.3}
ph_tr=phases(Otr); ph_tg=phases(Otg)
_,_,_,_,H1tr,_=policy_forward(W,Otr.reshape(-1,64)); H1tr=H1tr.reshape(100,500,256)
_,_,_,_,H1tg,_=policy_forward(W,Otg.reshape(-1,64)); H1tg=H1tg.reshape(20,500,256)
w7=W['W2'][7]
tab=[]
for u in range(256):
    row=[u,w7[u]]
    for ph in ('approach','near','release','open'):
        row+= [H1tr[ph_tr[ph],u].mean(), H1tg[ph_tg[ph],u].mean()]
    tab.append(row)
df=pd.DataFrame(tab,columns=['u','w7','appr_tr','appr_tg','near_tr','near_tg','rel_tr','rel_tg','open_tr','open_tg'])
df['sel']=df.near_tr-df.appr_tr      # phase selectivity near vs approach
df['a7contrib_near_tg']=df.w7*df.near_tg
print('a7 bias b2[7]=%.3f ; mean a7 pre-clip near: train %.2f target %.2f'%(W['b2'][7], (H1tr[ph_tr['near']]@w7+W['b2'][7]).mean(), (H1tg[ph_tg['near']]@w7+W['b2'][7]).mean()))
print('units most selective for NEAR vs APPROACH (|sel|>1.2), with a7 weight:')
print(df[np.abs(df.sel)>1.2].sort_values('sel').round(2).to_string(index=False))
print('phase sizes train', {k:int(v.sum()) for k,v in ph_tr.items()}, 'target', {k:int(v.sum()) for k,v in ph_tg.items()})
```