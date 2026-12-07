HYPOTHESIS: A pure constant 3-step (0.15 s) delay on all actions pushes the high-gain feedback directions of the policy into a 10-16 step limit cycle that disturbs the grasp and swings the gripper command open.

That was an indexing error: a training episode has its first grasp near the end of the episode, so the window ran past step 499. I will bound the window and rerun the same check. The prediction is unchanged. The original should be unstable on the target and transition states, and the Kc=10 candidate should be stable on nearly all of them, including at d=4.

```python
sets={}
for nm,tsel,heldf in [('tgt 10-60',range(10,60,10),False),('tgt 60-110 (grasp)',range(60,110,7),False),('tgt 150-490',range(150,490,28),False)]:
    sets[nm]=(np.concatenate([oG[:,t] for t in tsel]),False)
sets['tgt held']=(oG[hl[:,0],hl[:,1]],True) if 'hl' in globals() else (oG[[e for e in range(20) for t in range(120,495,19) if G['is_success'][e,t]],[t for e in range(20) for t in range(120,495,19) if G['is_success'][e,t]]],True)
tl=np.array([(e,t) for e in range(100) if 40<tA[e]<450 for t in range(tA[e]-6,tA[e]+14,4)]); sets['train grasp/lift']=(T['obs'][tl[:,0],tl[:,1]],True)
sets['train calm reach']=(np.concatenate([calm(e,t,1.,4,False) for e in succ for t in (30,60,80)]),False)
sets['train calm hold']=(np.concatenate([calm(e,t,1.,4,True) for e in succ for t in (150,250,350,450)]),True)
C={'orig':np.eye(7),'pj13':np.diag(Sv(13,1.)),'pj10 j1=.6':np.diag(Sv(10,.6)),'uniform.25':.25*np.eye(7)}
for nm,(ob,h_) in sets.items():
    print(nm,'n=%d'%len(ob))
    for c,M in C.items():
        r3=radii(ob,h_,M,3); r4=radii(ob,h_,M,4); print('     %-11s d3 med %.3f p95 %.3f unstable %.3f | d4 unstable %.3f'%(c,np.median(r3),np.percentile(r3,95),(r3>1.005).mean(),(r4>1.005).mean()))
```