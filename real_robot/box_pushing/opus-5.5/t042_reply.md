HYPOTHESIS: The main cause is the target controller's ±0.15 per-component velocity cap together with the real Spot's slower response, acting on a strongly self-latching policy. The policy holds a manoeuvre through its unclipped last_action input and releases it only when the observation crosses a learned boundary, so slower, distorted motion makes pushes run past the goal, e.g. target 15 releases only at e ≈ -24°.

The counterfactual is very clear. With the velocity part of last_action zeroed, the lateral output collapses from about -5 to -8 down to about -0.4, and it turns positive (reverse) once e falls below about -12°. So the sustained push in target 15 is held entirely by self-feedback, and its release came only at e ≈ -24°. In a latched (bistable) system, small input differences can move the release boundary, even if the average sensitivity is small. The halved base-velocity readings in the target (which Fix B corrects) could therefore delay releases. I will test this on the same window by comparing A and A+B outputs on the recorded observations, with last_action fed back as the edited policy would. I am looking for an earlier sign change of vy, or a weaker latched vy. More systematically, over all recorded target steps I will check where A+B's base outputs differ in sign from A's. If B releases latched pushes earlier near e ≈ 0, it directly counters the overshoot; if not, B is just neutral consistency.

```python
XA=X.copy(); XA[:,34:37]*=0.5
aA=fwd(WA,XA); aAB=fwd(WAB,XA)
df=pd.DataFrame({'t':tt[idx].round(1),'e':e[idx].round(1),'A_v':[np.round(a[:3],2).tolist() for a in aA],'AB_v':[np.round(a[:3],2).tolist() for a in aAB],
                 'meas_v':[np.round(r[[0,1,5]],2).tolist() for r in X]})
print(df.to_string())
# global: sign disagreement between A and AB on base outputs, target and train
for lab,Xall in [('target',Otg),('train',Otr)]:
    Xe=Xall.copy(); Xe[:,34:37]*=0.5
    if lab=='train': Xe[:,[0,1,5]]*=0.5
    a1=fwd(WA,Xe); a2=fwd(WAB,Xe)
    for j,nm in enumerate(['vx','vy','wz']):
        m=np.abs(a1[:,j])>0.05
        print(lab,nm,'sign flips A->AB: %.4f'%(np.sign(a1[m,j])!=np.sign(a2[m,j])).mean(), ' mean |a| A %.2f AB %.2f'%(np.abs(a1[:,j]).mean(), np.abs(a2[:,j]).mean()))
```