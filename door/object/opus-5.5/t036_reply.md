HYPOTHESIS: Near-frictionless gripper–handle contact in the target. The network regulates finger opening through its gripper output, and its set point in target turning states (~1.9–2.0 cm) is too low to keep the lever between the fingers without friction. The fingers close, the lever is squeezed out, the hand slides off the lever, and the network's finger-gated turning push collapses.

The sweep shows the network implements a finger-opening feedback. Over turning states, a7 rises with finger opening at about the same slope in both environments (~0.27 per cm, i.e. close when wide, open when narrow). It crosses zero, the effective set point under the sign-driven gripper, at ≈3.3 cm on training turning states but ≈1.9–2.0 cm on target turning states. In training the lever physically blocks the fingers around 3.4 cm, so the set point barely matters. In the target it decides where the fingers end up. While pulling, a7 stays positive at every opening (clamping) in both environments. This suggests recalibrating the gripper output's offset so the set point while turning moves up to ~3.5 cm. That is a shift of about −0.4 on a7, which keeps pulling mostly positive. Before deciding, I'll check the approach phase: the network's finger set point there, and how much the arm's approach actions would change if the fingers settled at the shifted set point. A large approach change would call for a phase-selective version.

```python
def setpoint(obs, shift=0.0, ws=np.linspace(0.0,0.04,41)):
    sp=np.full(len(obs),np.nan); A0=None
    vals=[]
    for w in ws:
        o=obs.copy(); o[:,60]=w; o[:,61]=-w; vals.append(act(o)[:,7]+shift)
    V=np.array(vals)  # ws x n
    for i in range(len(obs)):
        pos=np.where(V[:,i]>0)[0]
        sp[i]= ws[pos[0]] if len(pos) else 0.04   # smallest opening at which policy closes => fingers settle there
    return sp
for name,O in [('tr',O_tr),('tg',O_tg)]:
    ph=phases(O)
    for p,nm,stride in [(0,'approach',4),(1,'turning',4),(2,'pulling',10)]:
        idx=[(e,t) for e in range(20) for t in np.where(ph[e]==p)[0][::stride] if (p!=0 or t<first[e]+30)]
        obs=np.array([O[e,t] for e,t in idx])
        s0=setpoint(obs); s1=setpoint(obs,-0.4)
        print(name,'%-9s n %4d set point median %.4f (p25 %.4f p75 %.4f) | shift -0.4: median %.4f (p25 %.4f p75 %.4f)'%(nm,len(obs),np.median(s0),np.percentile(s0,25),np.percentile(s0,75),np.median(s1),np.percentile(s1,25),np.percentile(s1,75)))
```