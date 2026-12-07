HYPOTHESIS: the target's slower, weaker arm (about 0.72x speed and half the push force, with the commands also 2 steps late) lets the fingertip drift further from the nominal contact point during the sweep; on the less favourable door rotations (rot < 0.93) this exceeds the margin and the policy ends in its stall basin.

Scaling the velocity pathways cuts the period-6 oscillation but also changes the slow command content a lot (|Δ low-pass| 0.15-0.5 at s=0.5), and the real arm velocity amplitude of the oscillation is small (joint rms velocities 0.02 against sweep speeds of 0.1), so the chatter is probably a symptom and not the main cause of the failures. I'll go back to the margin picture: compare the arm and handle state at the moment the handle first passes 0.7 rad, as a function of door rotation, between all training episodes and the target episodes. That shows which variable the target shifts systematically and in which direction relative to the stall boundary, and so what the edit has to restore.

```python
def state_at(O, e, hv=0.7):
    idx=np.where(O[e,:,13]>hv)[0]
    if len(idx)==0: return None
    t=idx[0]; o=O[e,t]
    return np.concatenate([[t],o[14:21],o[10:13],o[60:62],o[35:42]])
cols=['t']+[f'q{j}' for j in range(7)]+['h2ex','h2ey','h2ez','gq0','gq1']+[f'v{j}' for j in range(7)]
rows_tr=[];rt=[]
for e in range(100):
    s=state_at(Otr_all,e)
    if s is not None and tr['success'][e]: rows_tr.append(s); rt.append(rot_tr[e])
rows_tr=np.array(rows_tr); rt=np.array(rt)
rows_tg=[];rg=[];lab=[]
for e in range(20):
    s=state_at(O_tg,e)
    if s is not None: rows_tg.append(s); rg.append(rot_tg[e]); lab.append(e)
rows_tg=np.array(rows_tg); rg=np.array(rg); lab=np.array(lab)
stall_mask=np.array([ (e in tg_st) for e in lab])
print('var     train slope/rot  train@rot=.9  train@rot=1.0 | target@.9 (fit)  target@1.0 (fit) | stall-vs-ok target mean diff')
for i,n in enumerate(cols):
    p_tr=np.polyfit(rt,rows_tr[:,i],1); p_tg=np.polyfit(rg,rows_tg[:,i],1)
    d=rows_tg[stall_mask,i].mean()-rows_tg[~stall_mask,i].mean()
    print(f'{n:5s} {p_tr[0]:9.3f} {np.polyval(p_tr,0.9):9.3f} {np.polyval(p_tr,1.0):9.3f} | {np.polyval(p_tg,0.9):9.3f} {np.polyval(p_tg,1.0):9.3f} | {d:8.3f}')
print('n train succ used',len(rt),' n target',len(rg))
```