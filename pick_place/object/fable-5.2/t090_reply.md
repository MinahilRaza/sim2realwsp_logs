HYPOTHESIS: The target carton is shorter (top about 5.7 cm above its origin instead of 7.5 cm), and the policy's timed, height-blind finger closing during the dive therefore meets the carton's top edge instead of its sides, so the carton is pinched, tipped or gripped too high and lost.

In the closed-loop model C3 does not deadlock in the ten failures: the hand keeps descending with open fingers and the gate releases 1.7–2.0 cm below the top in all ten, 2–19 steps later than the recorded first touch. Two concerns appear, though. After release the modelled touch comes 5–7 steps later at 3.5–5.6 cm, well past the 3.3 cm palm limit, so with C3 the palm would usually reach the carton top before the fingers do. And for seed 8, a recorded success, the modelled hand reaches only 1.26 cm, never releases, and rises away, which is the interaction with the velocity-coded lift trigger that I feared.

Before choosing between keeping C3, releasing earlier, or adding a velocity term, I need to understand the seed 8 case. I will print its step-by-step trace under C3 next to the recorded trajectory and the model under the original weights: depth, descent per step, horizontal offsets, finger command, and what the ungated gripper output would be on the same states. If the hand rises because the descent slows when the fingers stay open, an earlier release is indicated; if it is a model artefact (the original-weights model also diverges from the recording there), I will weigh it less.

```python
i8=[i for i,e in enumerate(eps20) if tg['seed'][e]==8][0]; e8=eps20[i8]; fm8=fms20[i8]; t08=t0s20[i8]
orec=tg['obs'][e8].astype(np.float64); top8=0.8+TOP_RATIO*(orec[5,9]-0.8)
def geom(ob):
    sf,sd,tl_,_=horiz_geom(ob); return sf*100,sd*100,tl_
sf_r,sd_r,tl_r=geom(orec[t08:t08+50]); sf_c,sd_c,tl_c=geom(ro_c['obs'][i8,:50]); sf_o,sd_o,tl_o=geom(ro_o['obs'][i8,:50])
raw_un=policy_forward(Worig,ro_c['obs'][i8,:50])[5]
crec=recon_c(tg['actions'][e8][:,7].astype(np.float64))
print('seed 8: k = model step (recorded first move at k=22). columns: recorded | model orig | model C3')
print(' k | rec depth  c   f   fwd  side | orig depth  c    f   fwd  side | C3 depth   c    f   fwd  side  raw7(C3) raw7(ungated on C3 state)  a_arm C3 (j1,j3,j5)')
for k in range(0,46,1):
    print('%2d | %5.2f %5.1f %5.1f %5.1f %5.1f | %5.2f %5.1f %5.1f %5.1f %5.1f | %5.2f %5.1f %5.1f %5.1f %5.1f   %6.2f  %6.2f    %s'%(
        k,(top8-orec[t08+k,51])*100,crec[t08+k],0.5*(orec[t08+k,60]-orec[t08+k,61])*1000,sf_r[k],sd_r[k],
        dep_o[i8,k],ro_o['c'][i8,k],ro_o['obs'][i8,k,60]*1000,sf_o[k],sd_o[k],
        dep_c[i8,k],ro_c['c'][i8,k],ro_c['obs'][i8,k,60]*1000,sf_c[k],sd_c[k],ro_c['raw7'][i8,k],raw_un[k,7],np.round(ro_c['act'][i8,k,[1,3,5]],2)))
```