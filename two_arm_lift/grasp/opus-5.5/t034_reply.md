HYPOTHESIS: robot0's gripper command ramp in the target runs at about half speed (r = 0.111 against 0.211), so its fingers reach the handle about 6-7 steps after the policy's state-driven lift/pull begins. Shifting robot0's close decision earlier (anticipation) restores the training timing.

The offline timing check gives clear numbers. In training, robot0's fingers reach the handle a median 13 steps (p10: 9) before its grip site has risen 1 cm. In the target with the original policy this margin shrinks to 7 (p10: 2.2), because the close takes 16 steps instead of 9. A lead bias restores it: δ = 0.5 gives 12 (p10: 5.6) and δ = 0.7 gives 16 (p10: 7.1), with the close-to-contact time back at 9-11 steps. F2 (velocity rescale) does not change contact timing, as expected: it acts on the arms, and this metric holds the arm trajectory fixed. A uniform bias also shifts a[7] in every other phase (hold, reopen). So I want to see whether the "keep the gripper open on the final approach" drive sits in identifiable h1 units that are quiet during holding and reopen events; a lead edit on those units would only act on the approach. I will decompose the a[7] pre-activation into per-unit contributions W2[7,j]·h1[j] in three situations: late approach (10 steps before close onset), steady hold (pot up, t > 100), and deliberate reopen events (a[7] < -0.5 after a first grasp). Then I will rank units by approach-specific negative contribution.

```python
def h1_of(Wd,S): return np.asarray(policy_forward(Wd,S)[4])
appr=[]; hold=[]; reop=[]
for e in range(100):
    o=tr['obs'][e]; a=tr['actions'][e]; ph=tr['phases'][e]; tc=close_onset(W,o)
    if tc>12: appr.append(o[tc-10:tc])
    m=ph[:,4]&(np.arange(500)>100); hold.append(o[m])
    g1st=tr['phase_first_step'][e,2]
    if g1st>=0:
        mm=(a[:,7]<-0.5)&(np.arange(500)>g1st+5); reop.append(o[mm])
SA=np.concatenate(appr); SH=np.concatenate(hold); SR=np.concatenate(reop)
print('n approach',len(SA),'hold',len(SH),'reopen',len(SR))
w7=np.asarray(W['W2'])[7]
CA=(h1_of(W,SA)*w7).mean(0); CH=(h1_of(W,SH)*w7).mean(0); CRp=(h1_of(W,SR)*w7).mean(0)
print('mean preact a7: approach %.2f hold %.2f reopen %.2f'%(CA.sum()+W['b2'][7], CH.sum()+W['b2'][7], CRp.sum()+W['b2'][7]))
diff = CA-CH
order=np.argsort(diff)
print('units most negative in approach relative to hold:')
for j in order[:12]: print(j, 'appr %.3f hold %.3f reopen %.3f  w7 %.3f'%(CA[j],CH[j],CRp[j],w7[j]))
```