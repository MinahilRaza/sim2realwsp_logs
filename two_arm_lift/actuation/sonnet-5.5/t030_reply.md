HYPOTHESIS: Robot0's joint controller is underdamped in the target (kp = 50, ζ ≈ 0.5). Repairing it needs added velocity damping on robot0's commands, plus a way to stop joint 1's heavily saturated reach command (pre-clip z ≈ 3) from driving it to 1.85× the trained speed.

Taking over the 7 least-influential units in each layer as damping relays (replacing their outputs by their means) changes the policy's actions by 0.042 on average, with a 99th percentile of 0.21, on all recorded steps. That cost is acceptable compared with the damping correction itself (about 1.93 × 0.1–0.3 rad/s ≈ 0.2–0.6). I can likely lower it by choosing units by their measured effect on the outputs. For joint 1, every linear option trades cruise speed against low-speed authority: any linear scaling or damping strong enough to cap the cruise speed also cuts the unsaturated command gain by about 3×. Two nonlinear options avoid that trade-off:
(a) a rank-1 edit of joint 1's output row along the network's own "reach-phase" direction in layer 1 (difference of mean activations between reach steps 0–25 and steps ≥ 60), so the command is reduced only while the network represents the reach;
(b) a smooth speed limiter on joint-1 velocity in the relay: about −1.93·v at low speed, rising to a slope of about −12 at high speed.
To judge (a), I'll compute the phase coordinate φ = (h1 − m_rest)·d/|d|² over time in training and target, together with how much joint 1's command exceeds 1 (z₁ − 1), and φ's spread in the hold. Option (a) is viable only if φ tracks the excess and stays near 0 with a small spread outside the reach. Otherwise I'll go with (b).

```python
m_rest=H1[:,60:].reshape(-1,256).mean(0); m_reach=H1[:,0:25].reshape(-1,256).mean(0)
dvec=m_reach-m_rest
def phi(Hx): return (Hx-m_rest)@dvec/(dvec@dvec)
_,_,_,_,h1g,_=[np.asarray(zz) for zz in policy_forward(W0,tg['obs'].reshape(-1,119))]
H1g=h1g.reshape(20,500,256)
Ztg_all=preclip_batch(W0,tg['obs'])
for nm,Hx,Z in [('train',H1,Zall),('target',H1g,Ztg_all)]:
    P=phi(Hx)
    print(nm,'step', list(range(0,64,4)))
    print('  phi mean   ', P[:,0:64:4].mean(0).round(2))
    print('  z1-1 mean  ', (Z[:,0:64:4,1]-1).mean(0).round(2))
    print('  phi std over steps>=150: %.3f, mean %.3f, 5-95pct %s'%(P[:,150:].std(), P[:,150:].mean(), np.percentile(P[:,150:],[5,95]).round(2)))
```