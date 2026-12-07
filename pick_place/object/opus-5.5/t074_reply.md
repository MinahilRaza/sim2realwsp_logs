HYPOTHESIS: The carton is about 3.7 cm shorter. The policy's approach is tuned to the training carton's top: its descent follows proprioception and its close onset follows arm-deceleration and finger-feedback cues, so in about half of target initial states the fingers first close above the shorter carton's top.

The network has clean, near-binary grasp-state units in layer 1. Unit 25 sits at −0.975 (sd 0.22) in pre-grasp approach frames with open fingers and +0.998 (sd 0.018) while holding; units 102, 53 and 70 (same sign) and 139, 130 and 214 (opposite sign) behave the same way. Their current weights to the gripper output are tiny (|W2| ≤ 0.05). Re-weighting their contribution would give the extra reluctance to close only in the "not holding" state, avoiding the early-release risk of a plain bias shift. This only helps if the units stay at their "open" value during the critical window between close onset and contact, while the fingers move from 40 to 25 mm. So I will trace the gate signal (the mean of the sign-aligned units) as a function of finger opening and time around close onset and grasp, in training and target episodes. If the gate stays near −1 until the fingers reach the carton and flips to +1 only after contact, the targeted edit is viable. If it flips at onset, it would not delay the commitment.

```python
GATE_U=[25,102,53,70,139,130,214]; GATE_S=np.array([1,1,1,1,-1,-1,-1])
def gate(h1): return (h1[...,GATE_U]*GATE_S).mean(-1)
for name,D in [('TRAIN',tr),('TARGET',tg)]:
    O=D['obs']; rows=[]
    for i in range(O.shape[0]):
        idx=np.where(O[i,20:,60]<0.035)[0]
        if not len(idx): continue
        t=idx[0]+20
        seg=O[i,max(t-4,0):t+10]; g_=gate(policy_forward(Worig,seg)[4])
        rows.append(np.c_[np.arange(-4,10)[:len(seg)],seg[:,60],g_,D['phases'][i,max(t-4,0)-1+np.arange(len(seg)),1] if t>4 else np.zeros(len(seg))])
    R=np.concatenate(rows)
    print(name,'gate vs finger opening (all frames from onset-4 to onset+9):')
    for lo,hi in [(0.038,0.041),(0.035,0.038),(0.03,0.035),(0.026,0.03),(0.023,0.026),(0.02,0.023),(0.0,0.02)]:
        m=(R[:,1]>=lo)&(R[:,1]<hi)
        if m.sum(): print(f'   fq [{lo:.3f},{hi:.3f}) n {m.sum():4d} gate mean {R[m,2].mean():+.2f} p10 {np.percentile(R[m,2],10):+.2f} p90 {np.percentile(R[m,2],90):+.2f} | grasped frac {R[m,3].mean():.2f}')
    for k in range(-4,10,2):
        m=R[:,0]==k; print(f'   step onset{k:+d}: fq {R[m,1].mean():.4f} gate {R[m,2].mean():+.2f}')
```