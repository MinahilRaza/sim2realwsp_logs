HYPOTHESIS: The target cube is larger and heavier; besides the hover sag (fixed by A+B+D), the policy's lateral approach has a ~36 % proportional tracking error plus a ≈+0.4 cm constant bias along the finger axis, because its lateral command weights the arm's own absolute displacement more than the cube's; removing the absolute-y pull and the bias (edit L04, now saved) centres the descent and should avoid fingertip-on-cube collisions.

The late slip-outs are a yaw-geometry mode of the fixed-yaw gripper (dropped cubes sit 1.4–2.8 cm off in x with fingers only 2.4–4 cm apart, i.e. wedged at a corner), not predicted by the descent offsets, and in the target the bigger cube was held in all 9 diagonal cases, so I will not add an x-direction edit. To finish the robustness assessment of L04 I check how the lateral correction extrapolates beyond the recorded cube range (cube displaced ±2–4 cm from recorded approach states: the vy response should stay monotone and proportional, with no new saturation), that the x/z commands and the gripper decision are unaffected by those displacements, and the output-saturation statistics per phase versus the base, since larger lateral commands on joints 0 and 2 could clip.

```python
Ws = current_weights()
print('extrapolation: approach states with cube displaced in y by d (cube_y+g2c_y); mean vy, vx, vz, a7 (base | L04)')
for d in [-0.04,-0.02,0.0,0.02,0.04]:
    O2=Oap[::3].copy(); O2[:,1]+=d; O2[:,8]+=d
    Ab=act_w(Wbase,O2); Al=act_w(Ws,O2); Vb_=vlat(Ab); Vl_=vlat(Al)
    print('  d=%+.2f: vy %+.4f | %+.4f   vx %+.4f | %+.4f   vz %+.4f | %+.4f   a7 %+.2f | %+.2f   sat frac %.3f | %.3f' % (d, Vb_[:,1].mean(), Vl_[:,1].mean(), Vb_[:,0].mean(), Vl_[:,0].mean(), Vb_[:,2].mean(), Vl_[:,2].mean(), Ab[:,7].mean(), Al[:,7].mean(), (np.abs(Ab[:,:7])>0.98).mean(), (np.abs(Al[:,:7])>0.98).mean()))
# arm displaced laterally by +-3cm (joints+eef+g2c): restoring response should be monotone
print('arm displaced in y (joints+eef+g2c), approach states: vy base | L04')
for d in [-0.03,-0.015,0.015,0.03]:
    O2=move_arm(Oap[::3],(0,d)); print('  dy=%+.3f: %+.4f | %+.4f' % (d, vlat(act_w(Wbase,O2))[:,1].mean(), vlat(act_w(Ws,O2))[:,1].mean()))
# per-phase output saturation (any joint |a|>0.98) base vs saved, train data
def sat_by_phase(Wd, o, idxs, dtab):
    ph={'early':[], 'approach':[], 'closing':[], 'lift':[], 'hover':[]}
    for i in idxs:
        t=dtab.t[i]; t=85 if pd.isna(t) else int(t)
        segs={'early':(0,20),'approach':(20,max(21,t-5)),'closing':(max(0,t-5),min(499,t+10)),'lift':(min(499,t+10),min(499,t+40)),'hover':(min(499,t+40),500)}
        for p,(s,e) in segs.items():
            if e>s: ph[p].append(np.abs(act_w(Wd,o[i,s:e])[:,:7])>0.98)
    return {p: np.concatenate(v).mean(0).round(3) for p,v in ph.items()}
sb_=sat_by_phase(Wbase,otr,range(100),dtr); ss_=sat_by_phase(Ws,otr,range(100),dtr)
for p in sb_: print('%-9s sat per joint base %s | saved %s' % (p, sb_[p], ss_[p]))
```