HYPOTHESIS: The target gripper's fingers are weak (force-limited, about 0.05 m/s). The policy's grasp approach brings the hand alongside the handle, which sits about 3.8 cm along the finger-opening axis (local +y). It then opens, so finger 1 has to push the lever aside. The weak target finger can't, so it stays blocked and the hand jams or hovers.

The gripper-frame view makes the geometry concrete. In all of these episodes the hand slides along its local x axis with the handle about 3.4–3.8 cm to the +y side, which is exactly the direction finger 1 opens. In the training twins finger 1 opens into the handle region and the handle slides into the gap (local y 0.038 → 0.011 within about 12 steps). In the target, finger 1 stalls at 0.000 (episode 7) or 0.023–0.032 (episodes 5, 14) and local y stays fixed at 0.031–0.038. So the learned approach depends on finger strength. Next I'll measure finger-handle contact over all 100 training episodes and the 20 target episodes. The contact signature is finger 1 lagging finger 2 during opening. I'll relate it to where the handle was, in gripper coordinates, when opening began, and to the outcome. If training contacts are frequent but harmless, and target contacts become jams, then avoiding contact during opening is the lever. If opening with the handle further away (larger local |x|) correlates with no contact, an earlier opening edit is supported.

```python
def contact_table(Ob,Ac,ids):
    rows=[]
    for i in ids:
        q1=Ob[i,:,60]; q2=-Ob[i,:,61]
        s=np.sign(Ac[i,:,7]); to=-1
        for t in range(15,200):
            if s[t:t+6].mean()<=-0.3 and q1[t]<0.01: to=t;break
        seg=slice(to, to+40) if to>=0 else slice(20,60)
        lag = (q2[seg]-q1[seg]).max()
        l,_ = to_local(Ob,i,to if to>=0 else 30)
        h=Ob[i,:,13]; tturn = np.argmax(h>0.2) if (h>0.2).any() else 999
        rows.append((i,to,round(l[0],3),round(l[1],3),round(l[2],3),round(lag,3),tturn,bool(Ob is Ot and tg['success'][i] or Ob is O and tr['success'][i])))
    return pd.DataFrame(rows,columns=['ep','t_open','lx','ly','lz','maxlag','t_turn','succ'])
ct_tr = contact_table(O,A,range(100)); ct_tg = contact_table(Ot,At,range(20))
print(ct_tg.to_string())
print('train: frac with lag>0.01', (ct_tr.maxlag>0.01).mean(), ' corr(lx,lag)', np.corrcoef(ct_tr.lx,ct_tr.maxlag)[0,1].round(2), 'corr(ly,lag)', np.corrcoef(ct_tr.ly,ct_tr.maxlag)[0,1].round(2))
print(ct_tr[ct_tr.maxlag>0.008].to_string())
print('train failures', ct_tr[~ct_tr.succ].to_string())
```