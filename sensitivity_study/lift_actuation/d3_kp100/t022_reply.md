HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions pushes the high-gain feedback directions of the policy into a 10-16 step limit cycle that disturbs the grasp and swings the gripper command open.

By the order I declared, v2a fails narrowly (2.1% of calm-hold states unstable at 1.3x) and v2b passes all seven sets at 1.0x and 1.3x, so v2b is selected. v2b has a cost. Its slower descent (0.46) leaves 9 of 99 episodes with less descent than the reopening margin, against 5 of 99 for v2a, so it trades some grasp-depth margin for hold stability. That condition is not fully met by either, and I set no numeric threshold for it. The seven sets were used for choosing, so they are not an independent test. I will now check v2b on episodes outside the 24 used to measure the gains and at other times, again reporting v1 and v2a for comparison. The block saves v2b only if it has zero unstable held-out states at d=3 and at most 1% at 1.3x. If it fails I will report that and not save.

```python
rest=np.array([e for e in range(100) if e not in set(succ.tolist()) and T['success'][e]==1 and 40<tA[e]<450]); print('held-out training episodes',len(rest))
held_sets={'HO calm reach':(np.concatenate([calm(e,t,1.,4,False) for e in rest for t in (25,50,72)]),False),
 'HO calm hold':(np.concatenate([calm(e,t,1.,4,True) for e in rest for t in (170,230,290,370,430,480)]),True),
 'HO dithered hold':(np.concatenate([T['obs'][e,t:t+1] for e in rest for t in (190,330,460)]),True),
 'HO tgt (odd times)':(np.concatenate([oG[:,t] for t in (15,37,66,97,137,171,243,311,389,467)]),False)}
hres={}
for nm,S_ in [('orig',np.ones(7)),('v1',S),('v2a',Sa),('v2b',Sb)]:
    M_=np.diag(S_); hres[nm]={}
    for s,(ob,h_) in held_sets.items():
        r=rad_g(ob,h_,M_,3,1.); r13=rad_g(ob,h_,M_,3,1.3); r4=rad_g(ob,h_,M_,4,1.); hres[nm][s]=((r>1.005).mean(),(r13>1.005).mean())
        print('%-5s %-20s n %d d3 med %.3f p95 %.3f unstable %.3f | 1.3x %.3f | d4 %.3f'%(nm,s,len(ob),np.median(r),np.percentile(r,95),(r>1.005).mean(),(r13>1.005).mean(),(r4>1.005).mean()))
ok_b=all(v[0]==0 and v[1]<=.01 for v in hres['v2b'].values()); print('v2b held-out criterion met:',ok_b)
if ok_b:
    W2=load_original('W2').copy(); b2=load_original('b2').copy(); W2[:7]*=Sb[:,None].astype(W2.dtype); b2[:7]*=Sb.astype(b2.dtype)
    print(save_edit('W2',W2),save_edit('b2',b2)); Wn=current_weights()
    print('gripper row diff',np.abs(Wn['W2'][7]-load_original('W2')[7]).max(), 'b2[7] diff',abs(Wn['b2'][7]-load_original('b2')[7]))
    ob=T['obs'].reshape(-1,60); o0=policy_forward(Wo,ob)[5]; o1=policy_forward(Wn,ob)[5]; print('max |new - S*orig| on all training obs',np.abs(o1[:,:7]-o0[:,:7]*Sb).max(),' gripper diff',np.abs(o1[:,7]-o0[:,7]).max())
    shutil.copytree('/work/edited','/work/best_2',dirs_exist_ok=True)
open('/work/notes.md','a').write("""
v1 FAILED its pre-stated check (calm hold 29% unstable at 1.3x): Kq was measured on dithering states, calm hold Kq is 1.5-1.7x higher. v2a (calm-hold gains, j1 .65 j3 .55) fails narrowly (2.1%), v2b (j1 .5, j3 .4) passes on selection sets; chosen by the order declared beforehand. Cost of v2b: 9/99 episodes short of grasp-depth margin vs 5/99 for v2a.
~30 output-map variants (uniform/per-joint/SVD/lead) compared by hand in linear analysis, runs 7-21; not an independent validation, see held-out run 22.
""")
```