HYPOTHESIS: The target gripper's command slews about 3x more slowly. Grasp fails because the finger-velocity brake sees only a third of the trained closing speed (E1 fixes this). Release is delayed by about 10–15 extra steps, during which the policy, still feeling the carton held, keeps sweeping in −x. This is a secondary failure mode of an estimated 10–15% of episodes once grasp works.

Replaying training hand trajectories suggests that most delayed releases would still land inside the compartment (96–97% for 15–20-step delays). That replay is optimistic, though, because in training the hand changes course once the fingers open. The target data are more direct: in all 10 target releases that succeeded, the carton travelled about −0.10 m in x between the open command and the actual release (0.04–0.11 → −0.005 to −0.056). Applying that offset to the training distribution of open-command positions (10th percentile x = −0.005) predicts about 10–15% of releases past the −0.095 edge. A release-side improvement is therefore worth having if a clean pathway exists. I will decompose the a7 output into per-unit contributions W2[7,u]·h1_u. The aim is to find the hidden units that produce the decline to "open" over the last ~12 steps before release, and to check whether they also drive grasp-time a7 or the arm. Release-specific units with little arm output could be shifted to fire earlier, which is an anticipation edit. If the decline is spread over many shared units, I will fall back to an arm-side option.

```python
x_,p0_,h0_,p1_,h1_,out_=policy_forward(W,tr['obs'][0,:2])
W2m=W['W2']; armeff=np.linalg.norm(M@(0.05*W2m[:7,:]),axis=0)*100  # cm/step per unit activation
relH=[];grH=[]
for e in range(100):
    t=first_open_after_carry(tr,e)
    if t is not None and 15<t<480:
        h1=policy_forward(W,tr['obs'][e,t-12:t+1])[4]; relH.append(h1[-1]-h1[0])
    if e in closeT:
        t0=closeT[e]; h1=policy_forward(W,tr['obs'][e,t0-10:t0+4])[4]; grH.append(h1[-1]-h1[0])
relH=np.array(relH).mean(0); grH=np.array(grH).mean(0)
crel=W2m[7]*relH; cgr=W2m[7]*grH
print('total a7 change at release (t-12->t): %.2f ; at grasp (t0-10->t0+3): %.2f'%(crel.sum(),cgr.sum()))
idx=np.argsort(crel)[:15]
print('unit | dContrib release | dContrib grasp | W2[7] | arm effect cm/step per act')
for u in idx: print(f"{u:3d} {crel[u]:+.3f} {cgr[u]:+.3f} {W2m[7,u]:+.3f} {armeff[u]:.3f}")
cum=np.cumsum(np.sort(crel)); print('cumulative share of decline by top 5/10/20/40 units:',[round(cum[n-1]/crel.sum(),2) for n in [5,10,20,40]])
print('arm effect pct over all units',np.round(np.percentile(armeff,[10,50,90]),3))
```