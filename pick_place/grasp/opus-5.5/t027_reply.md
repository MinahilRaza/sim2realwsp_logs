HYPOTHESIS: The target gripper's command ramp is ~3.05x slower. Grasp failures come from (i) a premature lift, because the policy senses "fingers stopped" from a 3x smaller closing velocity, and (ii) a7 dithering when the fingers stall on the carton's edges: the slow ramp never builds squeeze force, whereas the fast training ramp pushes through. Release timing is a minor, path-dependent issue.

The release estimate shows that along the training arm paths, 13 extra steps of dead time would still drop the carton inside the compartment 99% of the time, because the hand decelerates and hovers over it. The seed 4/17 drops therefore come from abnormal carry paths, not from the release delay as such. Fix A removes some early a7 hesitations in seed 3 (steps 104-108 become a clean +1) but not the later period-2 dithering at the stalled width of 0.058 m. Next I'll classify all target failures and successes over the 30 steps after close onset by a7 sign-flip rate, width when the arm starts carrying, and whether the fingers stall above carton width. That tells me how much each mechanism matters and whether fix A alone could plausibly address most failures.

```python
def classify(O,A,P,e,on):
    a=A[e,on:on+35,7]; flips=(np.diff(np.sign(a))!=0).sum()
    dy=IX_tg[e,:,1]*1000 if O is O_tg else IX_tr[e,:,1]*1000
    carry=None
    for t in range(on,on+60):
        if (dy[t:t+4]>15).all(): carry=t;break
    w=O[e,:,60]-O[e,:,61]
    wc = w[carry] if carry else np.nan
    # stall: fingers stopped (|qvel|<0.004 for 3 steps) while w>0.05 and not grasped, within 40 steps of onset
    st=None
    for t in range(on+2,on+40):
        if (np.abs(O[e,t:t+3,62])<0.004).all() and w[t]>0.05 and not P[e,t,1]: st=t;break
    return flips, carry, round(float(wc),4), st, (round(float(w[st]),4) if st else None)
rows=[]
for e in range(20):
    f,c,wc,st,wst=classify(O_tg,A_tg,tg['phases'],e,otg_[e])
    ftr,ctr,wctr,sttr,wsttr=classify(O_tr,A_tr,tr['phases'],idx[e],otr_[e])
    rows.append((tg_seed[e],bool(tg['success'][e]),otg_[e],f,c,wc,st,wst,ftr,ctr,wctr,sttr))
print(pd.DataFrame(rows,columns=['seed','succ','close_on','a7flips35','carry_on','w_at_carry','stall_on','w_stall','TR_flips','TR_carry','TR_w_carry','TR_stall']).to_string(index=False))
```