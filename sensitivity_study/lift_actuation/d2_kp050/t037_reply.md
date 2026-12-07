HYPOTHESIS: The 2-step action delay destabilises the policy's arm feedback loop (the oscillatory mode at about 0.115 cycles/step has |λ| ≈ 1.08 in the target vs 0.99-1.01 in training). The resulting arm wobble, through the policy's joint_vel → gripper pathway, produces early close flickers (grasp too high on the cube) and runs of "open" commands during hold (slips and drops).

The band-separated analysis gives a clear but counterintuitive result. The look-ahead makes the target oscillatory mode worse (1.079 → 1.14 at τ = 0.05 s and 1.22 at τ = 0.1 s), and with the training plant it inflates the high-frequency band (1.43 → 2.27). Constant-velocity extrapolation adds derivative action, and through a 2-step delay at this frequency (about 83° of delay phase lag) that derivative action no longer damps. Consistently, reducing the velocity or position feedback helped. Since the pending actions are not observable, a true Smith predictor is impossible, and the standard remedy for a delayed loop is to lower its gain, i.e. how strongly the policy acts. I'll evaluate uniform scaling of the 7 arm-action outputs by 0.7 and 0.5 (W2 rows and b2), velocity-pathway reduction combined with output scaling, and, for reference, ×2 (restoring the force lost to halved stiffness, expected worse). I'll also check how often the arm outputs' unclipped pre-activations exceed 1/k, i.e. whether saturated motions such as the descent stay saturated after scaling. A scale that pulls the target oscillatory mode to about 1.0 or below while keeping the drift band near 1 and keeping saturated approach motions saturated supports a gain-reduction fix.

```python
cands={'orig':Worig,'out*0.7':scale_out(Worig,0.7),'out*0.5':scale_out(Worig,0.5),
       'vel*0.5,out*0.7':scale_out(scale_in(Worig,'joint_vel',0.5),0.7),'out*2':scale_out(Worig,2.0)}
for phase,S in [('hold',Shold_tg),('approach',Sapp_tg)]:
    for nm,W in cands.items():
        print(phase, nm, '(drift, osc, high):', eval_bands(W,S,phase,pl))
# unclipped pre-activation distribution for arm actions (target data, all phases)
P=pre_out(Worig,obs_tg)[:,:7]
print('frac |pre|>1', (np.abs(P)>1).mean(0).round(3)); print('frac |pre|>1.43', (np.abs(P)>1.43).mean(0).round(3)); print('frac |pre|>2', (np.abs(P)>2).mean(0).round(3))
PA=pre_out(Worig,Sapp_tg)[:,:7]; print('approach: frac |pre|>2 per joint', (np.abs(PA)>2).mean(0).round(3), 'median |pre| j1,j3', np.median(np.abs(PA[:,[1,3]]),0).round(2))
```