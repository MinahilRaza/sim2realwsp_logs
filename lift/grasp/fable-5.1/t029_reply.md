HYPOTHESIS: the stiff target contact punishes lateral imprecision at the descent/close (finger landing on a yawed cube's corner → wedge; off-centre squeeze → push-out), and after a loss the OOD cube quaternion freezes the policy; the policy's own hold regime is not height-anchored, so a too-low asymmetric grasp (ep6) cannot be fixed by re-anchoring height.

No virtual height shift (cube, eef or both, ±1–4 cm) produces a lift command from the ep6 hold regime (mean joint-2 action stays within −0.22…+0.05 versus −0.5 in a real lift), so the stationary hold is not a height-regulated state and I will not pursue that. Instead I will quantify the policy's lateral centring during the approach: for all training episodes, the lateral offset |gripper_to_cube_xy| as the eef descends through z = 0.95, 0.90, 0.87, 0.85, 0.83 and at the close onset, and the fraction of first-attempt failures/wedges (cube tilt > 10° before close) as a function of the offset at z = 0.85 and the yaw; if the lateral correction largely stops below z ≈ 0.87 while offsets of >1 cm remain, strengthening the lateral pathway (gripper_to_cube x/y inputs) before the close is a candidate fix.

```python
def offset_profile(R,i):
    O=R['obs'][i]; z=O[:,47]; out={}
    for zz in [0.95,0.90,0.87,0.85,0.83]:
        t=np.argmax(z<zz) if (z<zz).any() else None
        out[f'off@{zz}'] = np.linalg.norm(O[t,7:9]) if t is not None else np.nan
    return out
prof=pd.DataFrame([offset_profile(tr,i) for i in range(100)])
print('TRAIN lateral offset (m) during descent: mean / median / 90%')
print(prof.agg(['mean','median',lambda s: s.quantile(0.9)]).round(4).to_string())
print('TARGET'); print(pd.DataFrame([offset_profile(tg,i) for i in range(20)]).agg(['mean','median']).round(4).to_string())
# wedge/tilt occurrence vs offset at 0.85 and yaw, training
ftr2 = ftr.copy(); ftr2['wedge']=ftr2.tilt_pre>10
print(ftr2.groupby(pd.cut(ftr2.off85,[0,0.01,0.015,0.02,0.05]))[['wedge','lifted40']].agg(['mean','count']))
print(ftr2[ftr2.wedge][['ep','off85','offc','relyaw','tilt_pre','lifted40','succ']].to_string(index=False))
```