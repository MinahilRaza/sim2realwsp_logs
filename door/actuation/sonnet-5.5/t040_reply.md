HYPOTHESIS: the same stall exists in training (episode 11, rotation 0.89), so it is a property of the policy that the target's weaker, delayed arm triggers on more door rotations; if I can see how training episode 11 enters it, I can tell which factor the edit has to counter.

The offline numbers for the candidate edits are in place: C (g 1.5, dynamic inputs ×1/g) raises the commanded-torque ratio from 0.59-0.72 to 0.81-0.92 of training in all phases, keeps the velocity-loop radius at 0.81, and A (gain only) pushes it up to 0.91. Before choosing between them I need more mechanistic evidence for what makes an episode stall, which the 100 training rollouts can provide. Training episode 11 stalls at handle = 0.78 in the same basin, so I'll compare its timeline (handle, handle-to-eef geometry, posture, gripper) with matched training episodes of similar low rotation that succeed (e.g. episodes 2, 4, 5 which also have low rotation) and with the target version of episode 11.

```python
low_rot_ok=[e for e in range(100) if rot_tr[e]<0.9 and tr['success'][e]]
print('train low-rot (<0.9) successful eps:',low_rot_ok[:12])
def tl(O,A_,e,ts,label):
    print('---',label,'ep',e,'rot',round(float(door_feats(O,e)[5]),3))
    for t in ts:
        o=O[e,t]; print(f't={t:3d} h={o[13]:5.2f} hinge={o[6]:.3f} h2e={o[10:13].round(3)} q={o[14:21].round(2)} gq={o[60:62].round(3)} a={A_[e,t,:4].round(2)} ag={A_[e,t,7]:+.2f}')
ts=[30,45,60,75,90,105,120,135,150,170,200]
tl(Otr_all,Atr_all,11,ts,'TRAIN ep11 (stalls)')
tl(Otr_all,Atr_all,low_rot_ok[0],ts,'TRAIN low-rot success')
tl(Otr_all,Atr_all,low_rot_ok[1],ts,'TRAIN low-rot success')
```