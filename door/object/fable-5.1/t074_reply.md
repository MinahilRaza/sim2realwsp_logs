HYPOTHESIS: The target handle resists turning so at first touch it does not yield under the descending gripper; the fingers, still mostly closed at that moment, are blocked on top of the handle, the policy keeps a7 sign-neutral, so the fingers never straddle the handle (needed to push it down and to hook it for the pull), and the eef is shoved toward the robot and slides off before the latch releases.

Unit 29 is a clean "within ~10 cm" detector in both envs (+0.97 far, −0.6 at 8–10 cm, −1…−0.3 closer, and +1.00 again once the door is open), so adding δ to W2[7,29] with −δ on b2[7] opens the fingers one phase earlier (from ≈10 cm, t≈24) without touching the far approach or the open phase. The cost is that the network perceives the fingers opening ~10 steps earlier during the final descent. I now quantify both sides on recorded data: (a) predicted finger opening at first contact per target episode for H4 versus H4+unit29 (δ = 0.3, 0.4); (b) the implied change of arm actions in the final approach (t=22–45) when the finger inputs are replaced by the model-predicted finger trajectory under the new a7 commands, including the direction of the change (push projection and eef direction via the fitted Jacobian). If (b) is small or benign (not a premature descent) the earlier opening is worth adding.

```python
def make_H29(d79,d65,d29):
    w2=W['W2'].copy(); b2=W['b2'].copy()
    w2[7,79]+=d79; w2[7,65]+=d65; w2[7,29]+=d29; b2[7]-=(d79+d65+d29)
    return {'W2':w2,'b2':b2}
cand={'H4':dict(W,**make_H(0.8,0.3)),'H4+29(0.3)':dict(W,**make_H29(0.8,0.3,0.3)),'H4+29(0.4)':dict(W,**make_H29(0.8,0.3,0.4)),'H4+29(0.6)':dict(W,**make_H29(0.8,0.3,0.6))}
tc=[]
for e in range(20):
    d=np.abs(Otr[e]-Otg[e]).max(axis=1); t0=int(np.argmax(d>1e-4)); tc.append(t0 if 30<=t0<=70 else int(np.argmax(D_tg[e]<0.035)))
print('(a) predicted grip at first contact (target): ')
for lab,Wx in cand.items():
    g=[predict_grip(Wx,Otg,Atg,e,T=70)[0][tc[e]-1] for e in range(20)]
    print(f'  {lab:12s} min {min(g):.3f} median {np.median(g):.3f} frac>=0.035 {np.mean(np.array(g)>=0.035):.2f}  low eps: {[ (e,round(float(v),3)) for e,v in enumerate(g) if v<0.035]}')
print('(b) approach side effect on TRAIN episodes (t=22..45): arm |dA| when finger inputs = model-predicted fingers under new a7')
for lab,Wx in cand.items():
    dAs=[]; dpush=[]; eefdir=[]
    for e in range(100):
        q,_=predict_grip(Wx,Otr,Atr,e,T=46)             # predicted finger pos under new policy (open loop on recorded states)
        X=Otr[e,22:46].copy(); X[:,60]=q[21:45]; X[:,61]=-q[21:45]
        a_new=policy_act(W,X)[:,:7]; a_old=Atr[e,22:46,:7]
        dAs.append(np.abs(a_new-a_old).mean()); dpush.append((push(a_new)-push(a_old)).mean()); eefdir.append((J@(a_new-a_old).mean(0)))
    print(f'  {lab:12s} mean|dA| {np.mean(dAs):.3f} (max ep {np.max(dAs):.3f})  mean dpush {np.mean(dpush):+.3f}  mean eef dir change (x,y,z) {np.mean(eefdir,0).round(3)}')
# reference: how different are arm actions between consecutive training episodes at same t (natural variability)
print('reference natural |dA| between matched train/target eps before contact (t<30):', np.abs(Atr[:20,:30,:7]-Atg[:20,:30,:7]).mean().round(4), '; between random train episode pairs t=22..45:', np.abs(Atr[:50,22:46,:7]-Atr[50:100,22:46,:7]).mean().round(3))
```