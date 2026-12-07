HYPOTHESIS: The target gripper's command ramp is ~3.05x slower. Fix A (finger-velocity recalibration) restores much of the policy's "wait while the fingers close" behaviour, but some episodes still carry a residual carry drive before contact, and I need to identify where it comes from.

On kinematically constructed "slow-closing at grasp height" sequences from all 20 target episodes, fix A reduces the share of pre-contact states with carry intent from 0.52 to 0.31. It never produces premature lift (0.00 vs 0.03), drives the hand down harder (dz about -50 vs -30 mm/step), and leaves post-contact behaviour unchanged (qvel = 0 there). Six episodes (2, 7, 8, 10, 21, 22) still show carry intent before contact under fix A. I'll trace dy along those sequences and run an input-group attribution at their carry states, to see whether the residual drive comes from finger width, hand depth, joint velocity or carton-relative position. If it comes from the width shrinking (the policy reading "narrow fingers = grasped"), a complementary reading fix on width may be justified. If it comes from arm state, it's timing the network can't infer from the gripper.

```python
for e_seed in [10,21,22,7]:
    e=int(np.where(tg_seed==e_seed)[0][0]); t0=final_close(A_tg,e); seq=construct_seq(O_tg[e,t0])
    dA,_=intent_of(seq,WA); dO,_=intent_of(seq,W_orig)
    print('seed',e_seed,'t0',t0,'w0 %.4f'%(seq[0,60]-seq[0,61]))
    print('  w   ', (seq[:,60]-seq[:,61]).round(3)[:20])
    print('  dyA ', dA[:20,1].round(0)); print('  dyO ', dO[:20,1].round(0))
    # attribution at a carry state i* under A: swap groups to state 0 values
    i=int(np.argmax(dA[:15,1])); base=dA[i,1]
    att={}
    for k,v in F.items():
        s=seq[i].copy(); s[v]=seq[0][v]; d,_=intent_of(s[None],WA); att[k]=round(d[0,1]-base,1)
    # also swap to a 'wide fingers' version
    print('  i*',i,'dyA',round(base,1),'swap-to-i0 effects', {k:v for k,v in att.items() if abs(v)>3})
```