HYPOTHESIS: the target gripper's finger force limit is far lower, so finger 1 is blocked by the lever tip when the fingers open while the hand is already descending onto the lever (training relies on the finger shoving the lever), producing wedges; pull slips add inefficiency

Counterfactual input swaps (gripper joints, handle angle, offsets) did not change the stalled arm command much, so the policy is not simply gated on finger opening; the stall is a mechanical wedge the policy's repeated approach command cannot resolve. To design a kinematic fix (where the lever tip must be relative to the pads when they open) I need the lever geometry: I will reconstruct from the training turn phase how the handle site moves (y and z vs handle angle) to locate the latch pivot relative to the tip, and tabulate, for all 20 target and 100 training episodes, the hand's offsets (hy, hz) at the moment finger 1 passes 0.015 and 0.025, to see which approach geometries avoid blocking in the target.

```python
# lever geometry from training ep 5 turn: handle_pos vs angle
o=tr['obs'][5]; hq=o[:,13]; m=(hq>0.05)&(hq<1.55); idx=np.where(m)[0]
hp=o[idx,3:6]; th=hq[idx]
# fit handle_pos = c + R*(cos th * u + sin th * v) via least squares on data (model of data, allowed)
A=np.stack([np.ones_like(th),np.cos(th),np.sin(th)],1)
coef,_,_,_=np.linalg.lstsq(A,hp,rcond=None)
c,u,v=coef; print('pivot-ish c=',np.round(c,3),' cos-dir u=',np.round(u,3),' sin-dir v=',np.round(v,3),' |u|=%.3f |v|=%.3f'%(np.linalg.norm(u),np.linalg.norm(v)))
print('handle_pos at angle 0:', np.round(c+u,3), ' at pi/2:', np.round(c+v,3), 'door_pos', np.round(o[0,0:3],3))
# blocking analysis: offsets when q0 crosses 0.015 and 0.025
def cross_info(o):
    q0=o[:,60]; out=[]
    for thr in [0.015,0.025,0.035]:
        t=np.argmax((q0>thr)&(np.arange(500)>25)); out+= [t, o[t,11], o[t,12]]
    return out
C_tg=np.array([cross_info(tg['obs'][e]) for e in range(20)]); C_tr=np.array([cross_info(tr['obs'][e]) for e in range(100)])
print('target: ep, [t,hy,hz] at q0>0.015 | at q0>0.025 | at q0>0.035 ; q0max')
for e in range(20): print(e, np.round(C_tg[e],3), round(S_tg[e,5],3), 'succ',int(tg['success'][e]))
print('train hy at q0>0.025: mean %.3f std %.3f min %.3f max %.3f'%(C_tr[:,4].mean(),C_tr[:,4].std(),C_tr[:,4].min(),C_tr[:,4].max()))
print('train hz at q0>0.025: mean %.3f std %.3f'%(C_tr[:,5].mean(),C_tr[:,5].std()))
```