HYPOTHESIS: the target environment multiplies the arm stiffness by about 0.6 and delays every action by 2 steps; the arm arrives at the handle in a shifted posture, with q0 higher and q2 lower than in training, and from that posture the policy's own fixed point (joints 2 and 3 saturated, handle stalled) is reached.

The offline torque check shows that, in the target, the original policy commands only 0.4-0.8 of the training torque in the contact phases (and 0.54-0.92 before contact), and that g = 1.6 with the dynamic inputs scaled by 1/g brings this to about 0.7-1.1 (pre-contact mean about 0.95), while leaving the velocity-loop radius at 0.81 (the same as the original target), or 0.71 with s = 0.4. Before settling on g, I want to know where the posture shift originates. If the stalled episodes already differ from the successful ones at the first handle contact, before any load, then the cause lies in the free-space approach (which the arm model describes well), not in contact. I'll compare the posture at first contact (handle_qpos > 0.05) between matched train/target episodes and between target stalls and successes.

```python
def first_contact_state(O, e, thr=0.05):
    idx=np.where(np.abs(O[e,:,13])>thr)[0]
    if len(idx)==0: return None
    t=idx[0]; o=O[e,t]; return np.concatenate([[t],o[14:21],o[10:13],o[60:62],o[35:42]])
cn=['t']+[f'q{j}' for j in range(7)]+['h2ex','h2ey','h2ez','gq0','gq1']+[f'v{j}' for j in range(7)]
S_tr=[];S_tg=[];ids=[]
for e in range(20):
    a=first_contact_state(O_tr,e); b=first_contact_state(O_tg,e)
    if a is not None and b is not None: S_tr.append(a);S_tg.append(b);ids.append(e)
S_tr=np.array(S_tr);S_tg=np.array(S_tg);ids=np.array(ids)
stm=np.array([e in tg_st for e in ids])
print('n matched',len(ids),' stall n',stm.sum())
print('var   train(mean)  target(mean) | tgt-train diff (mean±sd over eps) | stall-ok (target)  | stall-ok (train same eps)')
for i,n in enumerate(cn):
    d=S_tg[:,i]-S_tr[:,i]
    print(f'{n:5s} {S_tr[:,i].mean():9.3f} {S_tg[:,i].mean():9.3f} | {d.mean():8.3f} ± {d.std():.3f} | {S_tg[stm,i].mean()-S_tg[~stm,i].mean():8.3f} | {S_tr[stm,i].mean()-S_tr[~stm,i].mean():8.3f}')
# eef distance profile at first contact: distance and approach speed
print('t_contact per ep (train, target):',S_tr[:,0].astype(int),S_tg[:,0].astype(int))
```