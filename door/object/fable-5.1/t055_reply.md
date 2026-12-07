HYPOTHESIS: The target handle resists turning and its reaction pushes the eef off the lever; the policy's push is additionally suppressed because it learned to use finger opening as a phase cue (fingers open ↔ turning phase; closed ↔ approach), so when the fingers close in the target (nothing holds them open once the eef is off-centre) the network reads "approach" and attenuates the push, accelerating the slide-off and stall.

The fine swaps show the two finger positions alone account for 0.44 of the 1.10 push deficit (0.47→0.91), the eef–lever offsets another 0.35 (→1.26 together), and the rest is velocity/orientation/joint-pose consequences. The finger dependence is a spurious cue: in training the fingers are always ≥0.03 open during the turn, so the network's behaviour at half-closed fingers was never trained near the lever, only during the approach where it does not push. A targeted input-side edit is to make the network perceive the fingers as fully open regardless of their real state (fold W0's gripper-qpos columns into b0 at the "open" value and zero them), which removes the spurious gate while leaving the rest of the computation intact. I now compute that edit and check: push on target turn states (expect ≈0.9), action changes on training data by phase (should be small in the turn/open phases), and what happens to a7.

```python
Xn_tr=normalize(Otr); 
m_turn_tr=mtr
open_vals_raw=np.array([0.039,-0.039])   # fully open finger positions seen in training turn phase
print('training turn-phase grip qpos mean', Otr[mtr][:,60:62].mean(0).round(4), ' 90th pct', np.percentile(Otr[mtr][:,60],90).round(4), np.percentile(Otr[mtr][:,61],10).round(4))
x_open=(open_vals_raw-mean[60:62])/np.sqrt(var[60:62]+NORM['epsilon']); print('normalised open values', x_open.round(2))
def make_grip_open_edit(Wbase, cols=(60,61), xval=x_open):
    W0n=Wbase['W0'].copy(); b0n=Wbase['b0'].copy()
    for c,xv in zip(cols,xval):
        b0n+=W0n[:,c]*xv; W0n[:,c]=0
    return {'W0':W0n,'b0':b0n}
E1=dict(W); E1.update(make_grip_open_edit(W))
a_tg=policy_act(E1,Ptg); a_tr_turn=policy_act(E1,Ptr)
print('E1 push target turn %.2f (orig 0.47) | matched train %.2f (orig 1.57)'%(push(a_tg).mean(), push(a_tr_turn).mean()))
a_tr_all=policy_act(E1,Otr)
for ph,m in masks_tr.items(): print(f'train {ph}: mean|dA| arm {np.abs(a_tr_all[m][:,:7]-Atr[m][:,:7]).mean():.3f}  a7 {np.abs(a_tr_all[m][:,7]-Atr[m][:,7]).mean():.3f}  push orig {push(Atr[m]).mean():.2f} new {push(a_tr_all[m]).mean():.2f}')
wins=[(0,12),(12,25),(25,40),(40,55),(55,150),(150,250),(250,500)]
print('train p(a7>0) orig:', [round(float((Atr[:,a:b,7]>0).mean()),2) for a,b in wins]); print('train p(a7>0) E1  :', [round(float((a_tr_all[:,a:b,7]>0).mean()),2) for a,b in wins])
a_tg_all=policy_act(E1,Otg)
print('target p(a7>0) orig:', [round(float((Atg[:,a:b,7]>0).mean()),2) for a,b in wins]); print('target p(a7>0) E1  :', [round(float((a_tg_all[:,a:b,7]>0).mean()),2) for a,b in wins])
# push in early target turn (handle<0.5) and late
early=Ptg[:,13]<0.5
print('target push early(h<.5): orig %.2f E1 %.2f | late: orig %.2f E1 %.2f'%(push(policy_act(W,Ptg[early])).mean(), push(a_tg[early]).mean(), push(policy_act(W,Ptg[~early])).mean(), push(a_tg[~early]).mean()))
```