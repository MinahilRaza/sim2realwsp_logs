HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach lands the fingertips on the loop/rim while still inboard, and its continued saturated downward push creates friction that stops the outward slide, so the hand never reaches the bar.

Raising v from 40 to 50 mm/step did not increase the net upward intent (median +8–9 mm/step) because the policy's pre-clip downward commands on the shoulder/elbow joints exceed 1 and the gate's offset only brings them part of the way back; so the lift-off is slow (~1 mm/step) and a hop still travels 2–3.5 cm outward. A larger offset that fully saturates those joints in the "up" direction would give a fast, nearly vertical lift-off (outward progress then happens only during the free descent, ~1–2 cm per hop), which is the creeping behaviour I want. I now scan v (50–150 mm/step) on the gate-on stall states for net up/out intent and joint saturation, and check the implied b2/W2 magnitudes; I expect net up to rise to +25–35 mm/step and the outward component to shrink, while gate-off behaviour is unaffected by construction.

```python
for v_ in [0.05,0.08,0.12,0.15]:
    Wt=build(v=v_, band=(-0.030,-0.010), lift_thr=0.92)
    _,_,_,_,h1n,outn=policy_forward(Wt,Ostall); gact=np.where(which_s==0,h1n[:,G0],h1n[:,G1]); onm=gact>0
    res=[]; sat=[]
    for n,(i,t,which) in enumerate(stall):
        a=np.clip(outn[n],-1,1); sl=slice(0,7) if which==0 else slice(8,15)
        q=o_tg[i,t,19:26] if which==0 else o_tg[i,t,69:76]; J=jac(q,B0 if which==0 else B1, np.pi/2 if which==0 else -np.pi/2)
        res.append(to_frame(o_tg,i,t,which,J@(0.05*a[sl]))); sat.append((np.abs(a[sl])>0.99).mean())
    res=np.array(res)*1000; sat=np.array(sat)
    print(f'v={v_:.2f}: gate-on net up {res[onm,2].mean():+5.1f} (10/50/90 {np.percentile(res[onm,2],[10,50,90]).round(1)}), out {res[onm,0].mean():+5.1f}, side {res[onm,1].mean():+5.1f}; sat frac {sat[onm].mean():.2f}; W2 col max |.| {np.abs(Wt["W2"][:,G0]).max():.2f}, b2 shift joint1 {Wt["b2"][1]-Wo["b2"][1]:+.2f}')
```