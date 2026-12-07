HYPOTHESIS: The policy uses robot0's finger velocity as its "fingers still travelling" signal, which keeps the hand in its approach/press motion during closing and releases the lift when the fingers stop; in the target environment robot0's gripper slews at half rate, so this signal is half as strong, the hand stops pressing and starts lifting before the fingers have clamped handle0, and the grasp is missed or misplaced.

During closing in training the hand is still finishing its approach: over the 9.6-step closing interval it moves on average (-10.7, -1.4, -15.4) mm, with commands of about (-16, -5, -16) mm/step, the same direction as the earlier free approach; the sideways component I saw is simply the continuing approach. This raises the key question for the longer target closing: once the hand has arrived, does it stay put while the "fingers travelling" signal persists, or does it keep drifting? The answer depends on whether the hand has already come to rest before the fingers stop in training (an equilibrium from contact or from position feedback) or is still moving. I will align training episodes on the moment the close command saturates and print the hand velocity and handle offset step by step, and do the same for target episodes where the hand waited during a slow closing.

```python
def aligned_stats(O, full0, offs=range(-12,4), maxf=150):
    V=[];D=[];Z=[]
    for e in range(O.shape[0]):
        f=full0[e]
        if f<=14 or f>maxf: continue
        v=np.diff(O[e,:,54:57],axis=0)*1000
        V.append([v[f+o] for o in offs]); D.append([O[e,f+o,13:16]*1000 for o in offs])
    return np.array(V),np.array(D)
V,D=aligned_stats(obs_tr,full0_tr)
offs=list(range(-12,4))
print('TRAIN aligned to full0 (n=%d)'%len(V)); print('offset   ',offs)
for ax,nm in enumerate('xyz'): print(f' hand v{nm} mean', V[:,:,ax].mean(0).round(2))
for ax,nm in enumerate('xyz'): print(f' d0{nm} mean   ', D[:,:,ax].mean(0).round(1))
print(' |v| speed mean', np.linalg.norm(V,axis=-1).mean(0).round(2))
# fraction of training episodes in which hand is essentially at rest (speed<0.5 mm/step) at offsets
print(' frac hand at rest (<0.5mm/step)', (np.linalg.norm(V,axis=-1)<0.5).mean(0).round(2))
# training episodes with long closing (dither) : does hand stay put? pick episodes where full0-cs >= 14
long=[e for e in range(100) if cs_tr[e]>5 and 0<full0_tr[e]<150 and full0_tr[e]-cs_tr[e]>=14]
print('train episodes with closing >=14 steps:', long, [int(full0_tr[e]-cs_tr[e]) for e in long])
for e in long[:6]:
    cs,f=cs_tr[e],full0_tr[e]
    print(' ep',e,'succ',int(tr['success'][e]),'eef xyz displacement cs->full0 (mm)',((obs_tr[e,f,54:57]-obs_tr[e,cs,54:57])*1000).round(1),' last 6 steps displacement',((obs_tr[e,f,54:57]-obs_tr[e,f-6,54:57])*1000).round(1),'d0 at full0',(obs_tr[e,f,13:16]*1000).round(0))
```