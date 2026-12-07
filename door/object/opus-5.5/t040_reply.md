HYPOTHESIS: Near-frictionless gripper–handle contact in the target. The policy "anticipates" needing more grip as it turns: its finger set point falls from 3.4 to 1.6 cm as the handle turns, which squeezes the lever harder. That works with friction (the lever blocks the fingers at ~3–3.5 cm), but in the target the squeezed lever is simply ejected. The fingers follow the set point (2.9 → 1.3 cm), the hand loses the lever, and the network's finger-gated push turns outward.

This is a clear mechanistic difference. In training the commanded set point drops with handle angle while the actual opening stays 3.0–3.6 cm (blocked by the lever, i.e. a firm squeeze). In the target the actual opening tracks the set point almost exactly (0.0288/0.0290, 0.0241/0.0232, 0.0187/0.0185, …), so nothing blocks the fingers. The natural repair is to stop the squeeze from closing the fingers below lever width while turning, by shifting or rescaling the gripper readout. The remaining concern is the approach phase. I'll quantify how much arm actions change before contact if the fingers sit at the set point a −0.4 shift would produce (the realistic consequence, rather than fully open). As a reference I'll report the size of normal step-to-step action variation there.

```python
idx=[(e,t) for O_,E in [(O_tr,range(100))] for e in E for t in range(0,(first[e] if e<20 else 40)+20,2)]
obsA=np.array([O_tr[e,t] for e,t in idx])
s0=setpoint(obsA); s1=setpoint(obsA,-0.4)
a_act=act(obsA)
oS0=obsA.copy(); oS0[:,60]=s0; oS0[:,61]=-s0; oS1=obsA.copy(); oS1[:,60]=s1; oS1[:,61]=-s1
a0=act(oS0); a1=act(oS1)
print('approach states n',len(obsA),' actual finger median %.4f set point0 median %.4f set point(-0.4) median %.4f'%(np.median(obsA[:,60]),np.median(s0),np.median(s1)))
print('mean |a| arm',np.abs(a_act[:,:7]).mean(0).round(2))
print('mean |a(sp-0.4) - a(sp0)| arm',np.abs(a1-a0)[:,:7].mean(0).round(3))
print('mean |a(actual) - a(sp0)| arm (natural deviation)',np.abs(a_act-a0)[:,:7].mean(0).round(3))
# step-to-step variation of actions in approach
dA=np.abs(np.diff(A_tr[:,:40,:7],axis=1)).mean((0,1)); print('step-to-step |da| in approach',dA.round(3))
```