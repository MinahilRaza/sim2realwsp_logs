HYPOTHESIS: in the target the network starts the gripper closing at a larger gripper-to-cube distance than in training, for matched episodes, because some input group is shifted. That makes the grasp land higher on the cube (offsets of −2 to −3 cm, where −2.4 cm is the success limit), and the missed grasps (episodes 4 and 15, closed on nothing) are the same effect in extreme form.

Late statistics confirm the lift plateau is the same (eef z ≈ 0.864 in both), and success is decided by the grasp offset: failing episodes have cube-to-eef offsets of −3.5 to −5.6 cm, and some successes sit near the limit. My grasp-distance computation was invalid (the finger starts below 0.03), so I'll redo it properly. For each matched episode I'll find the step where a7 first exceeds 0 while the finger is still open, and the distance at that step. Then I'll swap input groups between matched train and target states to see which group makes a7 higher in the target.

```python
def trigger(O,A,e):
    t=np.where((A[e,:,7]>0)&(O[e,:,56]>0.0385)&(np.arange(500)>20))[0]
    return t[0] if len(t) else -1
rows=[]
for e in range(20):
    t1=trigger(O_tr,A_tr,e); t2=trigger(O_tg,A_tg,e)
    rows.append((e,t1,t2,np.linalg.norm(O_tr[e,t1,7:10]) if t1>=0 else np.nan,np.linalg.norm(O_tg[e,t2,7:10]) if t2>=0 else np.nan, O_tr[e,t1,47],O_tg[e,t2,47]))
R=np.array(rows)
print("ep | t_trig tr, tg | dist tr, tg | eef_z tr, tg"); print(np.round(R,3))
print("mean trigger dist train %.4f target %.4f ; mean eef_z %.4f vs %.4f"%(np.nanmean(R[:,3]),np.nanmean(R[:,4]),np.nanmean(R[:,5]),np.nanmean(R[:,6])))
# matched-state swaps: for each ep, target state at its trigger step; train state with closest dist (finger open, approach) 
groups=dict(OBS_FIELDS)
sw={g:[] for g in groups}; a7_base=[]; a7_trainstate=[]
for e in range(20):
    t2=int(R[e,2])
    if t2<0: continue
    d2=np.linalg.norm(O_tg[e,t2,7:10])
    dd=np.linalg.norm(O_tr[e,:150,7:10],axis=1); cand=np.where(O_tr[e,:150,56]>0.0385)[0]
    t1=cand[np.argmin(np.abs(dd[cand]-d2))]
    ot=O_tg[e,t2].copy(); otr=O_tr[e,t1]
    a7_base.append(act(Wd,ot[None])[0,7]); a7_trainstate.append(act(Wd,otr[None])[0,7])
    for g,s in groups.items():
        o2=ot.copy(); o2[s]=otr[s]; sw[g].append(act(Wd,o2[None])[0,7]-a7_base[-1])
print("\ntarget trigger-state a7 (pre-clip): %.2f ; matched train state (same dist) a7: %.2f"%(np.mean(a7_base),np.mean(a7_trainstate)))
print("change in a7 when replacing ONE group of the target state by the matched train state's values:")
for g in groups: print(f"  {g:22s} {np.mean(sw[g]):+.3f}  (sd {np.std(sw[g]):.2f})")
```