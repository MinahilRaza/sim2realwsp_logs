HYPOTHESIS: The 2-step action delay plus the halved arm stiffness slow and destabilise the descent, so the policy's gripper output, which responds to sign only, issues sporadic close flickers well above the cube; these start the fingers closing early, the policy's positive feedback on finger closure then commits to the grasp about 1 cm too high, the fingers grip the top of the cube, and it is held low or slips.

The careful matched comparison resolves the earlier puzzle. When the fingers are still fully open, the policy's gripper output at the same height is essentially identical in both environments (a7 -0.457 on target states vs -0.485 on matched training states). So the early close is not the policy misreading its inputs at a given height. The binned shift (a7 about 0.3 higher at 3-4 cm) must come from states where the fingers have already begun closing: the target shows finger closing of 2-3.5 mm per 3 steps at 3-4 cm above the cube vs 0.4-0.7 in training, and a7 is positive 25-45% of the time there vs 6-13%. I'll trace the sequence in each matched episode: the first step where the fingers start moving (opening < 0.0795), the gripper-to-cube height at that moment, how many positive a7 flickers preceded it, and the eef descent speed. That will show whether early finger motion is triggered by isolated positive flickers that the delay and slow descent let accumulate, or by sustained positive output.

```python
def onset(d,e):
    o=d['obs'][e]; a=d['actions'][e]; op=o[:,56]-o[:,57]; gz=o[:,9]*100
    xy=np.linalg.norm(o[:,7:9],axis=1)
    t1=next((t for t in range(5,400) if op[t]<0.0795 and xy[t]<0.05), None)
    if t1 is None: return {}
    # positive flickers in 20 steps before t1
    pre=a[max(0,t1-20):t1,7]
    seq=''.join('+' if x>0 else '-' for x in a[t1-12:t1+4,7])
    return dict(t_onset=t1, gz_onset=gz[t1], npos_pre20=(pre>0).sum(), a7_seq=seq, vz_mm=(o[t1,47]-o[t1-3,47])/3*1000, op_t1p6=op[t1+6])
rows=[]
for e in range(20):
    rows.append(dict(env='tr',ep=e,**onset(tr,e))); rows.append(dict(env='tg',ep=e,**onset(tg,e)))
O=pd.DataFrame(rows); print(O.round(3).to_string())
print(O.groupby('env')[['gz_onset','npos_pre20','vz_mm']].median())
```