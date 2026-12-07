HYPOTHESIS: wrist velocity anomalies from the delayed-loop oscillation account for roughly half of the premature closing trigger (wrist-velocity contribution to a7 is 0.263 in the target against 0.125 in training, with a correlation of about 0.4 to the per-episode trigger-distance excess), so suppressing that oscillation is justified, but the edit should not strip authority from joints that do deliberate work at closing.

In the closing phase joint 5 has the largest action change from the current edit (|Δa5| = 0.21), and it participates only weakly in the unstable modes (0.14 approach, 0.12 hold). I'll test whether leaving joint 5 at its original gain, or at 0.8, still stabilises the loop with the edited network's Jacobians. I'll also look at how often the wrist joints' unclipped commands exceed 1/0.6 = 1.67 in the closing phase (those stay saturated after scaling).

```python
alts2={"A [.6,1,.6,1,.6,.6,.6]":[0.6,1,0.6,1,0.6,0.6,0.6],
       "A5 j5 orig [.6,1,.6,1,.6,1,.6]":[0.6,1,0.6,1,0.6,1.0,0.6],
       "A5b j5 0.8":[0.6,1,0.6,1,0.6,0.8,0.6],
       "A6 [.6,1,.6,1,.6,.8,.5]":[0.6,1,0.6,1,0.6,0.8,0.5],
       "A7 j0 .8, others .6":[0.8,1,0.6,1,0.6,0.8,0.6]}
print("osc |eig| (kp25,kp35): approach | grasp | hold")
for nm,gv_ in alts2.items():
    W=make_W(np.array(gv_,float)); print(f"{nm:34s}",[ (loop_eig_W(W,ph,25),loop_eig_W(W,ph,35)) for ph in ("app","grasp","hold")])
# unclipped wrist commands in closing phase (target states)
Sg=sub_states["grasp"]; au=act(Wd,Sg)
for j in (0,2,4,5,6):
    print(f"joint {j}: closing-phase unclipped |a|: mean {np.abs(au[:,j]).mean():.2f}; frac in (1,1.67): {np.mean((np.abs(au[:,j])>1)&(np.abs(au[:,j])<=1.67)):.2f}; frac >1.67: {np.mean(np.abs(au[:,j])>1.67):.2f}")
```