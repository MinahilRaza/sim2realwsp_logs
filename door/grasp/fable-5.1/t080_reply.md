HYPOTHESIS: the policy's gripper set-point stays "fully open" while the state looks like an approach (hand short of the handle, arm moving), so in marginal contacts it never clamps the engaged lever; the target's lower friction makes such contacts and in-grasp lever slides more frequent. The fix must add closing only once the lever is engaged (handle angle rising), not globally.

The fitted gripper model (target moves 0.004/step with sign(a7), lag 0.33; fits the data closely) shows that even a +0.15 output bias would cut the finger opening at contact from 0.031 to 0.020, because the opening relies on dithering weak commands — so a global bias is ruled out. I now search the h1 layer for units whose activation is small during the free approach (fingers opening) but consistently large once the lever is engaged (handle angle 0.05–0.4) and through turn/pull/hold, in both environments; such a unit would let a readout-weight increase on a7 implement "clamp when engaged" using a learned feature.

```python
def masks_for(O):
    dd=np.linalg.norm(O[:,:,10:13],axis=2); q=O[:,:,13]; z=O[:,:,6]; T=np.arange(500)[None,:].repeat(O.shape[0],0)
    appr=np.zeros_like(dd,bool)
    for e in range(O.shape[0]):
        tc=int(np.argmax(dd[e]<0.03)) if (dd[e]<0.03).any() else 60
        appr[e,30:tc]=True
    early=(q>0.05)&(q<0.4)&(z<0.05); late=((q>=0.4)&(z<0.05))|(z>=0.05); fist=T<30
    return appr,early,late,fist
a1,e1,l1,f1m=masks_for(Otr); a2,e2,l2,f2m=masks_for(tg['obs'])
S=pd.DataFrame({'appr':H1[a1].mean(0),'appr_sd':H1[a1].std(0),'early':H1[e1].mean(0),'early_sd':H1[e1].std(0),'late':H1[l1].mean(0),'fist':H1[f1m].mean(0),
                'appr_tg':H1tg[a2].mean(0),'early_tg':H1tg[e2].mean(0),'late_tg':H1tg[l2].mean(0),'stuck':H1[m_stuck].mean(0),'w7':W['W2'][7]})
S['score']=np.minimum(S.early.abs(),S.late.abs())-S.appr.abs()-S.appr_sd*0.5
S['sign_ok']=np.sign(S.early)==np.sign(S.late)
best=S[S.sign_ok].sort_values('score',ascending=False).head(12)
print(best.round(2).to_string())
```