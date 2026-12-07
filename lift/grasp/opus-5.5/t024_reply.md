HYPOTHESIS: The target cube is about 3× heavier. The policy's payload compensation, gated by its "gripper closed/holding" units, is sized for the light cube, so lifts in marginal grasps stall (ep 6) and normal holds sag/slip lower. Grasp-geometry failures (rotation out, ep 15) are aggravated by the weight.

The gate table shows the units have different meanings. Unit 191 is a "gripper closed" unit: +0.87 to +0.98 whenever the fingers are closed (closing on the cube, holding, the ep-6 stall at 0.91, and also closed on nothing). It is −0.75 in reach and −0.52 just before grasp. Units 125/64 track "holding" in normal holds but are only half on in the stalled low hold (g≈0.08), and unit 218 means "lifted" (off below 0.84 m). The payload is carried whenever the cube is in the closed gripper, so 191 matches the physics best. Its side effect is a small upward bias during empty-handed closures, which I will quantify. Before building the edit I also want to settle how the policy sets its holding height. I will regress, over training holds, the gripper hold height on the grasp offset (ez−cz). Slope ≈ 0 means the policy ignores where the cube sits in the grip, so any extra slip directly removes margin; slope ≈ 1 means it already regulates cube height. This decides whether a second, cube-height fix is worth pursuing.

```python
def hold_rel(O,n):
    r=[]
    for i in range(n):
        m=np.where(O[i,:,2]>0.845)[0]; m=m[m>=200]
        if len(m)<100: continue
        r.append((O[i,m,47].mean(), (O[i,m,47]-O[i,m,2]).mean(), O[i,m,2].mean(), O[i,m,45].mean(), O[i,m,0].mean()))
    return np.array(r)
ht=hold_rel(Otr,100); hg=hold_rel(Otg,20)
for nm,h in [('train',ht),('target',hg)]:
    s=np.polyfit(h[:,1],h[:,0],1); s2=np.polyfit(h[:,1],h[:,2],1)
    print(f"{nm}: n={len(h)} ez = {s[0]:+.3f}*offset + {s[1]:.4f} (corr {np.corrcoef(h[:,1],h[:,0])[0,1]:+.2f}) | cz = {s2[0]:+.3f}*offset + {s2[1]:.4f} | offset range {h[:,1].min():+.4f}..{h[:,1].max():+.4f}")
# closed-empty: how much does the policy command there?
X,P,ep,tt=phases(Otg); a=policy_act(W0,X[P['closed empty']]); print('target closed-empty: mean uz %.2f mm/step, mean |uz| %.2f'%(uz(a).mean()*1e3, np.abs(uz(a)).mean()*1e3))
X,P,ep,tt=phases(Otr); a=policy_act(W0,X[P['closed empty']]); print('train closed-empty: mean uz %.2f mm/step, mean |uz| %.2f'%(uz(a).mean()*1e3, np.abs(uz(a)).mean()*1e3))
a=policy_act(W0,X[P['reach far']]); print('train reach-far mean |uz| %.2f'%(np.abs(uz(a)).mean()*1e3))
```