HYPOTHESIS: in the target environment the cube–finger contact is much stiffer (the fingers no longer sink deep into the cube as they do in training), likely a heavier/harder cube, which removes the grasp margin the policy learned to rely on; failures are slips/pushed-out cubes and (ep6) a held cube that is never raised above 0.84 m.

Using the settled cube height the "penetration" metric shows training fingers continuing to sink into the cube over the hold (ep0: +1.2 cm → +4.9 cm, ep8 +1.9 → +3.1, ep15 +3.8 → +5.1), while in the target it stays constant or shrinks (ep0 +0.9 → +0.4), i.e. the target contact is stiff and the training contact was soft/forgiving. Before designing a fix I need to know why ep6 (target) hovers at eef z ≈ 0.84 with the cube in hand: either the arm sags under load (policy commands up but the arm does not follow) or the policy itself stops commanding upward motion. I will compare, over the ep6 hold window, the cumulative commanded joint displacement Σ0.05·a with the actual Δq per joint for target vs training, and print the mean actions; a large commanded-but-unrealised displacement would indicate load/sag, equal values would indicate the policy stops lifting.

```python
def cum_cmd_vs_actual(R,i,t0,t1):
    O=R['obs'][i]; A=R['actions'][i]
    cmd = 0.05*A[t0:t1,:7].sum(0); act = O[t1,10:17]-O[t0,10:17]
    return cmd.round(3), act.round(3), A[t0:t1].mean(0).round(2)
for (name,R,t0,t1) in [('tr ep6',tr,100,130),('tg ep6',tg,100,130),('tg ep6',tg,130,200),('tg ep6',tg,200,400),('tr ep0',tr,105,135),('tg ep0',tg,105,135)]:
    c,a,m = cum_cmd_vs_actual(R,i if False else int(name[-1]),t0,t1)
    print(name,t0,t1,'\n  cmd',c,'\n  act',a,'\n  mean action',m, ' eef z', R['obs'][int(name[-1])][[t0,t1],47].round(3), 'cube z', R['obs'][int(name[-1])][[t0,t1],2].round(3))
```