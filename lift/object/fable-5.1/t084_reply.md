HYPOTHESIS: The target cubes are ~0.25 cm larger per half-side and ~1.6x heavier, so (1) wider/asymmetric finger readings while holding feed an untrained common-mode finger direction that suppresses the lift command and, with the heavier payload and lower hang of the cube, let the held cube sag below 0.84 m, and (2) the policy's deterministic lateral offset along the finger axis (up to ~1.5 cm) that an 8 cm opening tolerated for 4.2 cm cubes now causes top collisions for 4.9 cm rotated cubes.

Hover gripper commands under F are essentially the same alternating pattern as the original: a7<0 steps are isolated (mean run length 1.01, p95 = 1) in both environments, so the integrated gripper target stays at full close and the grip is not weakened. The only longer runs (max 5 orig, 6 under F) occur in the target set; a run of 6 would bring the gripper target to -0.2, just at the opening width of a 4.9 cm cube, so I want to know where these runs occur: if they sit at the end of the sagging episodes (cube near 0.83-0.84 m, a state F is designed not to reach) or in recovery states, they are not representative of F's own hover; if they occur in a normal hold at 0.85-0.86 m, the gate/lateral terms are weakening the hold decision and I would reconsider the a7 output pathway. I will list the episodes, steps, cube heights and the a7 sequences around those runs.

```python
ph_tg = phase(otg,atg)
for lab,W,dz in [('orig',W_orig,0.0),('F recorded',W_b3,0.0),('F +1cm',W_b3,0.01)]:
    A = acts(W, shift_up(otg,dz) if dz else otg)
    for ep in range(20):
        m = ph_tg[ep]=='hover'
        if m.sum()<50: continue
        neg = (A[ep,:,7]<0)&m
        # find runs >=3
        t=0
        while t<500:
            if neg[t]:
                s=t
                while t<500 and neg[t]: t+=1
                if t-s>=3:
                    print(f'{lab:11s} ep{ep:2d} steps {s}-{t-1} len {t-s} | cube z {otg[ep,s,2]:.3f} g2c {otg[ep,s,7:10]*100} cm | halfopen {halfopen(otg[ep,s])*1000:.1f} mm | a7 seq {np.round(A[ep,max(0,s-3):t+3,7],2)}')
            else: t+=1
```