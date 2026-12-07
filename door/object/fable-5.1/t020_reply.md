HYPOTHESIS: in the target, the spring-loaded lever changes the hand/lever contact so that both fingers close during the turn (symmetric 0.03 → 0.015), and the policy, which learned to read finger positions (especially finger 2) as its "push the handle" cue, backs off (a[3] drops from ~1 to ~0.3), so the hand slides off the lever and the handle springs back.

The finger table shows that in training both fingers stay wide (f1 0.03-0.04, f2 −0.02 to −0.035) throughout the turn in every episode (1st-5th percentile of finger 2: −0.040/−0.040; 95th: −0.018), whereas in the target the fingers close symmetrically to 0.015-0.02 by the time the handle is at 0.3-1.2 rad (median finger 2 = −0.018, 95th percentile −0.012, outside the training range). Finger 2 is where the policy's strong sensitivity lies. I will now test the counterfactual on all target turn-phase states: set the finger observations to typical training values and see if the push actions (a[1], a[2], a[3], a[5]) and a[7] return to the training levels; and the reverse on training states (set fingers to target-like values) to see if that alone would kill the push. This will tell me whether making the policy robust to finger closure is the right lever.

```python
def turn_mask(o): return (o[:,:,13]>0.05)&(o[:,:,13]<1.3)&(o[:,:,6]<0.1)&(np.linalg.norm(o[:,:,10:13],axis=2)<0.05)
Xg=o_tg[turn_mask(o_tg)]; Xt=o_tr[turn_mask(o_tr)]
print("n target turn states", len(Xg), " n train turn states", len(Xt))
ag=policy_act(W,Xg); at=policy_act(W,Xt)
print("target turn mean action   ", ag.mean(0).round(2)); print("train  turn mean action   ", at.mean(0).round(2))
for f1,f2 in [(0.034,-0.027),(0.038,-0.032),(0.030,-0.022)]:
    X2=Xg.copy(); X2[:,60]=f1; X2[:,61]=f2; print(f"target w/ fingers set to ({f1},{f2}):", policy_act(W,X2).mean(0).round(2))
for f1,f2 in [(0.018,-0.018),(0.012,-0.012)]:
    X2=Xt.copy(); X2[:,60]=f1; X2[:,61]=f2; print(f"train w/ fingers set to ({f1},{f2}):", policy_act(W,X2).mean(0).round(2))
# only finger 2
X2=Xg.copy(); X2[:,61]=-0.027; print("target w/ only f2=-0.027:", policy_act(W,X2).mean(0).round(2))
X2=Xg.copy(); X2[:,60]=0.034; print("target w/ only f1=0.034:", policy_act(W,X2).mean(0).round(2))
```