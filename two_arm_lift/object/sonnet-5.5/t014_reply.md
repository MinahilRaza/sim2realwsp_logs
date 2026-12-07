HYPOTHESIS: the target pot is larger (handles 2.8 cm higher on a bigger body, 1.4 cm farther out). This causes two problems. (1) The open grippers land on top of the raised handle bar during the approach and get stuck (8 of the 10 failures). (2) Once lifted, the pot bottom sits about 2.8 cm lower for the same hand height, so the success margin shrinks (seed 11 ends at 9.7 cm). A heavier pot may add to (2).

The hold analysis shows target successes keep the pot bottom only 0.4-5.4 cm above the 10 cm threshold (training 3-8 cm). Hand heights are similar to training, because the handles sit 2.8 cm higher on the pot. Seed 11, a training success at 14.5 cm, ends at 9.7 cm and fails. To know whether the lift height is limited by the policy (it stops commanding up) or by force (it commands up but the arm cannot carry the weight), I'll compare commanded vs actual eef z in the hold phase (steps 250-500) for successful target and matched training episodes. I'll also compare the saturation of the arm actions. Persistently large upward commands with zero motion, larger in the target than in training, would indicate force saturation and a heavier pot.

```python
def hold_stats(O,A,eps_list):
    res=[]
    for e in eps_list:
        for r in (0,1):
            c=cmd_disp(O[e,250:499],A[e,250:499],r)
            a=A[e,250:499,0:7] if r==0 else A[e,250:499,8:15]
            res.append([c[:,2].mean()*1000, np.abs(a).mean(), (np.abs(a)>0.99).mean()])
    return np.array(res)
tg_succ=[e for e in range(20) if tg['success'][e]]
tr_matched=[idx[int(seeds_tg[e])] for e in tg_succ]
tr_succ_all=[e for e in range(100) if tr['success'][e]]
for nm,O,A,L in [('target succ',O_tg,A_tg,tg_succ),('train matched',O_tr,A_tr,tr_matched),('train all succ',O_tr,A_tr,tr_succ_all)]:
    h=hold_stats(O,A,L); print(nm,'cmd z mm mean',h[:,0].mean().round(1),'|a| mean',h[:,1].mean().round(3),'sat frac',h[:,2].mean().round(3))
# per-joint mean action in hold (signed), robot0 and robot1
for nm,O,A,L in [('target succ',O_tg,A_tg,tg_succ),('train matched',O_tr,A_tr,tr_matched)]:
    print(nm,'r0 mean a',A[L][:,250:499,0:7].mean((0,1)).round(2),'r1',A[L][:,250:499,8:15].mean((0,1)).round(2))
```