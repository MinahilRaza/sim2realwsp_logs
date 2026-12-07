HYPOTHESIS: The target gripper's command slews about 3x more slowly, so closing from the policy's usual close moment takes about 14 steps instead of about 6. The policy cannot hold the hand still for that long: its learned finger-velocity "brake" is a distributed, roughly constant sideways push, not a gate. So the root problem is that the close command comes too late relative to the hand's arrival.

The unit-level test rules out a separable brake pathway. The finger-velocity input is spread over many first-layer units (the top 20 carry only 18% of its weight), and each unit's effect is tiny and nearly the same in premature-carry states and early-closing states. E1 adds an almost constant +0.12 to +0.15 cm/step push along the finger axis whether or not a carry is starting. It cancels the premature carry (−0.182 → −0.037) but makes early closing push the hand sideways (+0.047 → +0.166). That could tip cartons in currently successful grasps such as seeds 5, 12 and 13. So I will examine the other fundamental fix: anticipation, i.e. start closing earlier during the approach so the remaining closing after the hand arrives is training-length. The risk is that the narrowing fingers hit the carton top before the hand has descended around it. I will check the approach geometry in training: the grip-site height above the carton centre (the top is at +0.08 m) and the horizontal offset at 12, 8 and 4 steps before the close command. I will also compute the gap the slow target gripper would have at each of those moments if closing began 8 or 12 steps early. If the grip site is already below the carton top by about t0−8, with the gap still above the carton's effective width (median 0.049 m), an 8-step anticipation is geometrically safe.

```python
rows=[]
for e,t0 in closeT.items():
    o=tr['obs'][e]
    if t0<15: continue
    if (o[t0,60]-o[t0,61])<0.07: continue
    rel=o[:,51]-o[:,9]; hor=np.linalg.norm(o[:,49:51]-o[:,7:9],axis=1)
    rows.append([rel[t0-12],rel[t0-8],rel[t0-4],rel[t0],rel[min(t0+6,499)],hor[t0-12],hor[t0-8],hor[t0-4],hor[t0]])
R=np.array(rows)
print('n',len(R))
print('grip site height above carton centre (m) median: t0-12 %.3f t0-8 %.3f t0-4 %.3f t0 %.3f t0+6 %.3f'%tuple(np.median(R[:,:5],0)))
print('   p10: ',np.round(np.percentile(R[:,:5],10,0),3),' p90:',np.round(np.percentile(R[:,:5],90,0),3))
print('horizontal offset (m) median: t0-12 %.3f t0-8 %.3f t0-4 %.3f t0 %.3f'%tuple(np.median(R[:,5:],0)))
# vertical approach speed before t0
vz=[]
for e,t0 in closeT.items():
    o=tr['obs'][e]
    if t0<15 or (o[t0,60]-o[t0,61])<0.07: continue
    vz.append((o[t0-8:t0+1,51]-o[t0-9:t0,51])*100)
print('eef z velocity cm/step t0-8..t0 median:',np.round(np.median(vz,0),2))
for L in [6,8,10,12]:
    print(f"if closing starts L={L} steps early at target rate: gap at t0 = {0.079-0.0024*L:.3f}; at t0-4 = {max(0.079-0.0024*max(L-4,0),0):.3f}")
```