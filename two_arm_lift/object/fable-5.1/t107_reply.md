HYPOTHESIS: The target pot body is ~1.2x larger (handles 2.8 cm higher, 1.4 cm further out); the policy's feed-forward descent brings the fingertips onto the top of the handle loop earlier (while the down command is still strong) and further inboard than in training, where the hand wedges instead of sliding onto the bar as it does in training.

The final candidate is saved. One more check of the float's Cartesian effect in the handle frame at the actual stall states: the shoulder lift (j1) also moves the hand horizontally, and I want to confirm that the net clipped command (policy + float) moves the hand up *and* still toward the bar (not inboard), for all 21 stall onsets and both arms, compared with the policy's own command there. If the float's horizontal component opposed the slide toward the bar it would need a j3/j5 rebalancing.

```python
rows=[]
for _,rw in dtg.iterrows():
    if rw.t0==0: continue
    e=int(np.where(tg['seed']==rw.seed)[0][0]); r=int(rw.arm); t0=int(rw.t0)
    o=O_tg[e,t0]; Hf=handle_frame(o,r)
    ao=policy_act(Worig,o[None])[0]; an=policy_act(W4,o[None])[0]
    mo=Hf@intended_batch(o[None],ao[None],r)[0]*1000; mn=Hf@intended_batch(o[None],an[None],r)[0]*1000
    rows.append((int(rw.seed), r, t0, *np.round(mo,1), *np.round(mn,1)))
dmv=pd.DataFrame(rows, columns=['seed','arm','t0','orig_in','orig_al','orig_up','new_in','new_al','new_up'])
print(dmv.to_string())
print(dmv.groupby('arm')[['orig_in','orig_up','new_in','new_up']].median().round(1))
print('new_up>0 in', int((dmv.new_up>0).sum()), '/', len(dmv), '; new_in<0 (toward bar) in', int((dmv.new_in<0).sum()), ' orig_in<0 in', int((dmv.orig_in<0).sum()))
```