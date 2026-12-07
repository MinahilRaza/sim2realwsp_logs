HYPOTHESIS: in the target the spring-loaded lever presses the hand differently so that finger 2 is never hooked (fingers stay symmetric) and the fingers are driven closed; the policy, which in training uses a pressed-in finger 2 with wide-open finger 1 as its "lever hooked, push" signal, misreads the symmetric, closing fingers as the grasp/pull phase and backs off before the handle reaches 1.57 rad.

The two training failures (ep9, ep11) are instructive: in both, finger 2 stayed at −0.040 (fully open, no lever contact) and the hand sat 1.7-2.5 cm beyond the lever tip in x, so the lever was never hooked and never turned fully; in all successful training turns finger 2 is pressed in to −0.02/−0.03 while finger 1 stays wide, i.e. finger-2 displacement is a genuine contact signal the policy exploits. In the target turn both fingers move symmetrically, so the lever is not pressing finger 2. I will now check whether the target's finger closure is purely commanded or partly external by simulating the fitted gripper rule (sign-incremental target, lagged tracking) on the recorded target a7 sequence and comparing with the recorded finger positions for several episodes; a large systematic gap would indicate an external closing force.

```python
def sim_finger(a7seq, q0, s=0.2, k=0.4, tgt0=None):
    tgt = tgt0 if tgt0 is not None else np.clip((0.02-q0)/0.02,-1,1); q=q0; out=[]
    for a in a7seq:
        tgt=np.clip(tgt+s*np.sign(a),-1,1); q=q+k*(0.02-0.02*tgt-q); out.append(q)
    return np.array(out)
for e in [2,3,0,19]:
    t0=45; simq=sim_finger(a_tg[e,t0:200,7], o_tg[e,t0,60]); rec=o_tg[e,t0+1:201,60]
    simtr=sim_finger(a_tr[e,t0:200,7], o_tr[e,t0,60]); rectr=o_tr[e,t0+1:201,60]
    print(f"ep{e} TARGET: recorded f1 @ steps 60,80,100,120,150,180:", [f"{rec[t-t0-1]:.3f}" for t in [60,80,100,120,150,180]], " model:", [f"{simq[t-t0-1]:.3f}" for t in [60,80,100,120,150,180]])
    print(f"ep{e} TRAIN : recorded f1:", [f"{rectr[t-t0-1]:.3f}" for t in [60,80,100,120,150,180]], " model:", [f"{simtr[t-t0-1]:.3f}" for t in [60,80,100,120,150,180]])
```