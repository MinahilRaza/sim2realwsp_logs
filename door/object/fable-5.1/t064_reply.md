HYPOTHESIS: The target handle resists turning and springs back when released; its reaction shoves the compliant eef toward the robot while the fingers — which in training cage the lever between them — drift shut because a7 is sign-neutral in contact, so the lever escapes the finger gap and the eef slides off (also right after latch release, ep0/ep7), the handle springs back and the door stays shut; half-closed fingers additionally attenuate the learned push.

Episodes 0 and 7 confirm the mechanism even after a full turn: with fingers at 0.010–0.017 the lever is already outside the finger gap (back finger at 0.9 cm vs lever at 1.9 cm toward the door), the eef slides to dy ≈ −0.05, the handle springs back from 1.55 to 1.15 and the door stops at 0.16; the one episode where the door opened at normal speed (ep19) shows the hinge itself is not the problem. I now build the a7 edit through unit 79 (plus optionally 65) with the compensating bias, and check per phase and per distance bin in both envs that: far approach and door-open a7 are unchanged, near-handle a7 becomes reliably negative (target p(a7<0) ≳ 0.85), and the arm outputs are untouched (row 7 only). I also quantify the expected push restoration using the original arm outputs on target near states with fingers set to open.

```python
def make_H(d79, d65=0.0):
    w2=W['W2'].copy(); b2=W['b2'].copy()
    w2[7,79]+=d79; w2[7,65]+=d65; b2[7]-=(d79+d65)
    return {'W2':w2,'b2':b2}
def bin_report(Wx,label):
    print(label)
    for name,O,Dd in (('TR',Otr,D_tr),('TG',Otg,D_tg)):
        a=policy_act(Wx,O.reshape(-1,64))[:,7].reshape(O.shape[0],-1); a0=np.where(name=='TR',Atr[...,7],Atg[...,7]) if False else (Atr[...,7] if name=='TR' else Atg[...,7])
        s=[]
        for hi,lo in bins:
            m=(Dd<hi)&(Dd>=lo)&(O[...,6]<0.3)
            s.append(f'[{lo:.3f},{hi:.3f}) {a[m].mean():+.2f}/{(a[m]<0).mean():.2f}')
        mo=O[...,6]>=0.3; s.append(f'OPEN {a[mo].mean():+.2f}/{(a[mo]<0).mean():.2f} (orig {a0[mo].mean():+.2f})')
        print('  ',name,' | '.join(s))
bin_report(W,'ORIGINAL (mean a7 / p(a7<0) per distance bin, door closed)')
for lab,(d79,d65) in {'H1 79+0.5':(0.5,0),'H2 79+0.7':(0.7,0),'H3 79+0.5,65+0.3':(0.5,0.3),'H4 79+0.8,65+0.3':(0.8,0.3)}.items():
    Wx=dict(W); Wx.update(make_H(d79,d65)); bin_report(Wx,lab)
# arm outputs unchanged check
Wx=dict(W); Wx.update(make_H(0.7,0.3)); print('max arm action change (should be 0):', np.abs(policy_act(Wx,Ptg)[:,:7]-policy_act(W,Ptg)[:,:7]).max())
# expected push with fingers open (original arm pathway) on target near states
Xo=Ptg.copy(); Xo[:,60]=0.039; Xo[:,61]=-0.039
print('push on target turn states: actual fingers %.2f -> fingers open %.2f ; early(h<0.5): %.2f -> %.2f'%(push(policy_act(W,Ptg)).mean(), push(policy_act(W,Xo)).mean(), push(policy_act(W,Ptg[early])).mean(), push(policy_act(W,Xo[early])).mean()))
```