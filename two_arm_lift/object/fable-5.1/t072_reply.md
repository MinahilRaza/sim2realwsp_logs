HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach lands the fingertips on the loop/rim while still inboard, and its continued saturated downward push creates friction that stops the outward slide, so the hand never reaches the bar.

Driving the shoulder joint to saturation gives a fast lift-off for arm1 (+25–28 mm/step up, ~0 outward) but arm0 needs a stronger offset because its policy pushes joint 1 harder (pre-clip up to +3) and its other joints add downward motion; adding the wrist (joint 5, +0.8) helps both. The side component (−28 for arm1) is the policy's own biased side servo (equilibrium ≈3 cm off the handle centre) that is latent in the stall states, not caused by the gate. I now evaluate per-arm output combinations for arm0 (joint1 −3.5/−4.5 with and without wrist +0.8) and confirm arm1's (joint1 −2.5, wrist +0.8), choosing the one with net up ≳ +12 mm/step in most gate-on stall states and small outward motion; then I build candidate 2 with per-arm directions, re-run the training-phase checks, and save it.

```python
cands0={'j1 -3.5':np.array([0,-3.5,0,0,0,0,0.]), 'j1 -3.5 w5 +0.8':np.array([0,-3.5,0,0,0,0.8,0.]), 'j1 -4.5 w5 +0.8':np.array([0,-4.5,0,0,0,0.8,0.]), 'j1 -4.5 w5 +1.2':np.array([0,-4.5,0,0,0,1.2,0.])}
d1=np.array([0,-2.5,0,0,0,0.8,0.])
for name,d0 in cands0.items():
    Wt=build_dir(d0,d1); onm,res=net_stall(Wt); m=onm&(which_s==0)
    print(f'arm0 {name:18s}: net (out,side,up) mean {res[m].mean(0).round(1)}, up pct10/50/90 {np.percentile(res[m,2],[10,50,90]).round(1)}, frac up>5 {np.mean(res[m,2]>5):.2f}, frac up>10 {np.mean(res[m,2]>10):.2f}')
# original policy side intent in stall states for reference
_,_,_,_,_,outo=policy_forward(Wo,Ostall); r0=[]
for n,(i,t,which) in enumerate(stall):
    a=np.clip(outo[n],-1,1); sl=slice(0,7) if which==0 else slice(8,15)
    q=o_tg[i,t,19:26] if which==0 else o_tg[i,t,69:76]; J=jac(q,B0 if which==0 else B1, np.pi/2 if which==0 else -np.pi/2)
    r0.append(to_frame(o_tg,i,t,which,J@(0.05*a[sl])))
r0=np.array(r0)*1000
for which in [0,1]: print(f'original policy in stall states arm{which}: (out,side,up) mean {r0[which_s==which].mean(0).round(1)}')
```