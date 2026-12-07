HYPOTHESIS: The target gripper's ramp is about 3x slower, causing three failure modes. The policy's arm-dynamics-driven switches (the lift latch and a7 sign blips during closing) fire before slow fingers reach the carton, so the arm lifts early or the fingers stall. The 20-step opening dead time also turns late releases into drops. Only the finger-velocity misreading is a pure sensing error, and that is what Fix A corrects.

Run 64 shows the closing-phase a7 blips that stall the slow fingers are driven by joint_vel (+0.59) and joint_acc (+0.75), not by finger inputs (+0.03 to +0.06). So Fix A does not reduce them (13.7% vs 12.1% negative). They are concentrated in seeds 2, 3, 6, 10, 14, 15 and 21, which include 4 of the 10 target failures (3, 10, 14, 21). In training the policy dithers just as much, but the fast ramp makes this harmless.

Before choosing a second, structurally different fix to compare with Fix A, I want to know if suppressing the lift latch would be enough to hold the arm at the initiation states. I will clamp latch units 58 and 19 to their pre-lift value (-1), optionally also 130 and 3 to +1, and recompute dz under Fix A. If clamping 58 and 19 alone makes dz negative at most premature-lift initiations, a latch-targeted pathway edit is viable. If all four must be clamped, the switch is too distributed for a justified targeted edit.

```python
def dz_clamped(W, obs, clamp):
    x,p0,h0_,p1,h1_,out_=policy_forward(W,obs)
    h=h1_.copy()
    for u_,val in clamp.items(): h[:,u_]=val
    o=np.clip(h@W['W2'].T+W['b2'],-1,1)
    Jb=jac_batch(obs[:,14:21].astype(np.float64))
    return np.einsum('nij,nj->ni',Jb,0.05*o[:,:7])[:,2]*1000, o[:,7]
init_list=[(3,148),(7,76),(8,60),(9,70),(22,80),(0,78),(18,83),(21,60),(10,62),(14,89),(2,51),(5,91),(11,98),(12,67),(1,106)]
Oi=np.array([TGO[int(np.where(seeds_tg==s)[0][0]),t] for s,t in init_list])
base,_=dz_clamped(Wc,Oi,{})
c2,_=dz_clamped(Wc,Oi,{58:-1.0,19:-1.0})
c4,a74=dz_clamped(Wc,Oi,{58:-1.0,19:-1.0,130:1.0,3:1.0})
print('(seed,t, w, dz FixA, clamp58/19, clamp all4)')
for i,(s,t) in enumerate(init_list):
    w_=Oi[i,60]-Oi[i,61]
    print((s,t,round(float(w_),3),round(float(base[i]),1),round(float(c2[i]),1),round(float(c4[i]),1)))
# how many h1 units flip between pre-lift and lift in training? (|delta h1|>1 at lift onset)
flips=[]
for s in range(100):
    o=TRO[s]; g=tr['phase_first_step'][s][1]
    if g<8: continue
    _,_,_,_,h1a,_=policy_forward(Wo,o[[g-6,g+3]])
    flips.append(np.abs(h1a[1]-h1a[0])>1.0)
flips=np.array(flips); fr=flips.mean(0)
print('h1 units that flip (|dh|>1) in >60% of training grasps:',[(int(j),round(float(fr[j]),2)) for j in np.argsort(-fr)[:15] if fr[j]>0.6])
```