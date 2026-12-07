HYPOTHESIS: the stiff target contact converts the policy's systematic lateral imprecision at the descent into wedges/push-outs; if that imprecision is a consistent bias (e.g. the gripper always trails the cube in x), it can be corrected by a perception or output bias rather than a gain change.

Edit A is saved and backed up. For the remaining failure class (wedge / off-centre grasp) I want to know whether the ~1.4 cm lateral offset at the start of the descent is random or systematic: I will compute the mean and spread of the signed offset vector gripper_to_cube (x, y) at z = 0.87, 0.85, 0.83 and at the close onset over the 100 training episodes (and the 20 target episodes), and its relation to the cube position relative to the table centre (does the policy under-reach for cubes far from the centre?). A consistent mean offset (say +1 cm in x) with a small spread would justify a bias edit; a zero-mean spread would not.

```python
def signed_offsets(R,n):
    rows=[]
    for i in range(n):
        O=R['obs'][i]; z=O[:,47]; sep=O[:,56]-O[:,57]
        tc = int(np.argmax((sep<0.075)&(np.arange(500)>60)))
        r={'cube_x0':O[50,0],'cube_y0':O[50,1]}
        for zz in [0.90,0.87,0.85,0.83]:
            t=int(np.argmax(z<zz)); r[f'gx@{zz}']=O[t,7]; r[f'gy@{zz}']=O[t,8]
        r['gx@close']=O[tc,7]; r['gy@close']=O[tc,8]; r['gz@close']=O[tc,9]; r['eefz@close']=O[tc,47]
        rows.append(r)
    return pd.DataFrame(rows)
so=signed_offsets(tr,100)
print('TRAIN signed gripper_to_cube offsets (m): mean / std'); print(so.agg(['mean','std']).round(4).to_string())
print('corr of offset at 0.85 with cube position:'); print(so[['cube_x0','cube_y0','gx@0.85','gy@0.85','gx@close','gy@close']].corr().round(2).loc[['gx@0.85','gy@0.85','gx@close','gy@close'],['cube_x0','cube_y0']])
sot=signed_offsets(tg,20); print('TARGET mean'); print(sot.mean().round(4).to_string())
```