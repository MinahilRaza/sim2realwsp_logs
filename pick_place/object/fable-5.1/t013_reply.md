HYPOTHESIS: The target carton is ~3.7 cm shorter; the policy's close command is triggered mainly by its own descent velocity (joint_vel) and by small hand-carton relative offsets, with a plunge whose depth is tuned to the training carton top, so on the shorter carton it closes when the grip site is only ~1 cm below the top edge.

The importance map shows the close command (a7) is driven most by joint_vel (±0.5 std → ∓0.43/+0.55), then by rel_pos_z and rel_pos_xy, with the sign "closer/smaller rel z → close and descend faster", whereas absolute eef z and milk z matter little. Thus the plunge is a velocity-fed sequence and the trigger is relative position. I will now measure, at the moment the close command first fires during the final descent in every training and target episode, the relative height (rel z, eef z − milk z), the hand's vertical speed and the hand height, to see how consistent the trigger condition is across episodes and whether the target close fires at the same rel z (then a pure trigger-threshold shift would not help) or at the same hand height.

```python
def close_event(D, e):
    o = D['obs'][e]; a = D['actions'][e]
    for t in range(30, 300):
        if a[t,7] > 0.5 and np.linalg.norm(o[t,49:51]-o[t,7:9]) < 0.04 and o[t,60] > 0.035:
            if (a[t:t+4,7] > 0).all():  # sustained close
                vz = (o[t,51]-o[t-1,51])
                return t, o[t,2], o[t,51]-o[t,9], o[t,51], vz, o[t,60]
    return None
rec_tr = []; 
for e in range(100):
    r = close_event(TR, e)
    if r: rec_tr.append((e,)+r)
rec_tr = np.array(rec_tr)
print('TRAIN close events', len(rec_tr))
print('  rel z pct 10/50/90       :', np.percentile(rec_tr[:,2],[10,50,90]))
print('  eefz-milkz pct           :', np.percentile(rec_tr[:,3],[10,50,90]))
print('  eef z pct                :', np.percentile(rec_tr[:,4],[10,50,90]))
print('  hand vz (m/step) pct     :', np.percentile(rec_tr[:,5],[10,50,90]))
rec_tg = []
for e in range(20):
    r = close_event(TG, e)
    if r: rec_tg.append((e,)+r)
rec_tg = np.array(rec_tg)
print('TARGET close events', len(rec_tg), 'episodes:', rec_tg[:,0].astype(int), 'success:', TG['success'][rec_tg[:,0].astype(int)])
print('  rel z                    :', np.round(rec_tg[:,2],3))
print('  eefz-milkz               :', np.round(rec_tg[:,3],3))
print('  eef z                    :', np.round(rec_tg[:,4],3))
print('  hand vz                  :', np.round(rec_tg[:,5],4))
print('  step                     :', rec_tg[:,1].astype(int))
# matched comparison
for i,s in enumerate(seeds):
    a = rec_tr[rec_tr[:,0]==s]; b = rec_tg[rec_tg[:,0]==i]
    if len(a) and len(b):
        print(f'seed {s:2d}: train close t={int(a[0,1])} relz={a[0,2]:.3f} eefz={a[0,4]:.3f} vz={a[0,5]*1000:.1f}mm | target t={int(b[0,1])} relz={b[0,2]:.3f} eefz={b[0,4]:.3f} vz={b[0,5]*1000:.1f}mm succ={TG["success"][i]}')
```