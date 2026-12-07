HYPOTHESIS: E2's gating holds up. Before the close, the edit adds under 0.8 mm/step commanded (mostly y, with a mean z of about −0.2 mm/step at the close). After the close it is a step to about +4.5 mm/step, with x and z moving together because the added joint-space direction follows J_z^T (the payload-gravity direction). This is as intended and nearly identical in train and target.

Still to verify is the gating unit's behaviour over the full range of situations. I will look at the distribution of unit 125's activation (layer 1) in approach, in the 10 steps around the close, and in hold, in both environments. In hold it should sit near +1 in every episode, including the marginal ones. I will also test how stable it is when cube mass or finger-opening varies, using the recorded failure episodes (2, 10, 15) as the hardest cases. The check passes if hold activations stay above about 0.9 with no dips in any episode, and approach activations stay near −1. Dips would mean a patchy feed-forward and a need to look for a better gating unit.

```python
def h1_125(W,O): 
    return policy_forward(W, O.reshape(-1,60))[4][:,125].reshape(O.shape[:-1])
Ho = h1_125(Wo, Otr); Hot = h1_125(Wo, Otg)   # original network activation = same gate (E1 shifts inputs slightly: use edited too)
He = h1_125(Wc, Otr); Het = h1_125(Wc, Otg)
print('unit125 original vs edited max abs diff', np.abs(Ho-He).max(), np.abs(Hot-Het).max())
fc_tr=first_close(Atr); fc_tg=first_close(Atg)
for nm,H,A,O,fc in (('train',He,Atr,Otr,fc_tr),('target',Het,Atg,Otg,fc_tg)):
    ap=np.zeros(H.shape,bool); hd=np.zeros(H.shape,bool); near=np.zeros(H.shape,bool)
    for e in range(H.shape[0]):
        ap[e,:max(fc[e]-10,0)]=True; near[e,max(fc[e]-10,0):fc[e]+15]=True
        hd[e,fc[e]+25:]=True
    hd &= (O[...,2]>0.84)
    print(nm,'approach: mean %.3f max %.3f | near-close mean %.3f | hold: mean %.3f min %.3f p1 %.3f p5 %.3f ; frac hold<0.9: %.4f'%(
        H[ap].mean(),H[ap].max(),H[near].mean(),H[hd].mean(),H[hd].min(),np.percentile(H[hd],1),np.percentile(H[hd],5),(H[hd]<0.9).mean()))
    # per-episode min over hold
    pm=[H[e][hd[e]].min() for e in range(H.shape[0]) if hd[e].any()]
    print('   per-episode min of gate in hold: worst 5', np.round(np.sort(pm)[:5],3))
for e in (2,10,15):
    print('target ep',e,'gate at t=[60,80,100,120,150,200,300,450]:',np.round(Het[e,[60,80,100,120,150,200,300,450]],2))
```