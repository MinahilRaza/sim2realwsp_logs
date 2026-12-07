HYPOTHESIS: The target handle has a return spring (with stiction) that the training handle lacks, so the lever no longer props the fingers open during the turn. The policy's own gripper loop closes them to a narrow set point, and its width-gated turning drive collapses.

The gated gripper edits do what I wanted on recorded states. With unit 248 at δ = 0.6, the target turning set point rises from 0.018 to 0.04 per finger and turning strength from 0.26 to 0.90. Target pull-phase strength rises from 0.29 to 0.98. Approach and engage set points are unchanged (0.0 and 0.04), and so is approach behaviour. Unit 2 at δ = 0.6 gives 0.83 / 0.82.

The open question is the pull phase. Both gates keep the fingers fully open while the door is being pulled. In training the policy pulls with partly closed fingers (pull set point 0.012), so I need to know whether pulling relies on gripping the lever. I will look at training pull-phase finger states (width, asymmetry), and at how the pull-direction action responds to a wide-open versus actual width in training and target pull states. If the pull drive is unchanged or stronger with open fingers, and training pull fingers are propped asymmetrically by the lever rather than clamped symmetrically, keeping the fingers open while pulling is safe.

```python
u_pull = atr[lab_tr=='pull'][:,:7].mean(0); u_pull/=np.linalg.norm(u_pull); print('pull direction', u_pull.round(2))
for name,o,lab in [('train',otr,lab_tr),('target',otg,lab_tg)]:
    for p in ['turn','pull','open']:
        X=o[lab==p]; f=X[:,gq]; a_=np.abs(f.sum(1))
        print(f'{name} {p}: width pct {np.percentile(f[:,0]-f[:,1],[10,50,90]).round(3)} asym>2mm {(a_>0.002).mean():.2f}  f1 med {np.median(f[:,0]):.3f} f2 med {np.median(f[:,1]):.3f}')
for name,X in [('train pull',otr[lab_tr=='pull']),('target pull',otg[lab_tg=='pull']),('train turn',Xtr),('target turn',Xtg)]:
    A=policy_act(W0,X); Y=X.copy(); Y[:,gq.start]=0.04; Y[:,gq.start+1]=-0.04; Y[:,S('gripper_qvel')]=0; Ao=policy_act(W0,Y)
    print(f'{name:12s} pull-dir proj actual {(A[:,:7]@u_pull).mean():.3f} -> fingers open {(Ao[:,:7]@u_pull).mean():.3f} | turn-dir {(A[:,:7]@u).mean():.3f} -> {(Ao[:,:7]@u).mean():.3f} | mean |da| {np.abs(Ao[:,:7]-A[:,:7]).mean():.3f}')
```