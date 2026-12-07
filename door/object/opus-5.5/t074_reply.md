HYPOTHESIS: The target handle has a return spring (with stiction) that the training handle lacks, so the lever no longer props the fingers open during turning and pulling. The policy's gripper loop closes them, and its finger-width-gated turning and pulling drives collapse. A gripper-opening gate driven by the policy's "handle engaged" unit 248 restores those drives.

In the hold phase the gated policy keeps pushing in the door-opening direction. In both environments no open-phase state gets a negative pull projection, so the door will not be pushed shut. The extra push concentrates on joints 3-5 (a3 rises to about 1). The training-turn comparison above used the symmetric set point as baseline, which overstates the change, because in training the lever props one finger at about 0.034-0.039 m. I will redo that comparison against the actually recorded training actions.

Now I will save A248 at δ = 0.6 as candidate 1. The edit touches W2[7, 248] and b2[7]: the gripper output pathway, through a unit the policy already uses to represent handle engagement. Before saving, the offline check it must pass on recorded situations: in target turning and pull states the gripper command must be opening (negative) at narrow finger widths, so the fingers return to wide open. In training approach states the gripper command sign must be unchanged. After saving I will reload the edit to verify these three checks on the stored weights.

```python
Wa = gate_edit(248, 0.6)
save_edit('W2', Wa['W2']); save_edit('b2', Wa['b2'])
import shutil, os
if os.path.exists('/work/best_1'): shutil.rmtree('/work/best_1')
shutil.copytree('/work/edited','/work/best_1')
Wcur = current_weights()
print('edited tensors', edited(), ' W2 diff entries', int((np.abs(Wcur['W2']-load_original('W2'))>0).sum()), ' b2 diff', (Wcur['b2']-load_original('b2')).round(3))
# offline checks on saved weights
def grip_sign_at(Wd, X, f):
    Y=X.copy(); Y[:,gq.start]=f; Y[:,gq.start+1]=-f; Y[:,S('gripper_qvel')]=0; return policy_forward(Wd,Y)[5][:,7]
for nm,X in [('tg turn',Xtg),('tg pull',otg[lab_tg=='pull'])]:
    print(nm, 'frac opening cmd at f=0.015: orig', (grip_sign_at(W0,X,0.015)<0).mean().round(3), ' edit', (grip_sign_at(Wcur,X,0.015)<0).mean().round(3))
Xa=otr[lab_tr=='approach']; print('train approach sign unchanged frac', (np.sign(policy_forward(Wcur,Xa)[5][:,7])==np.sign(policy_forward(W0,Xa)[5][:,7])).mean().round(4))
# training turn vs recorded actions, fingers (0.04,-0.04) under edit
Y=Xtr.copy(); Y[:,gq.start]=0.04; Y[:,gq.start+1]=-0.04; Y[:,S('gripper_qvel')]=0
A1=policy_act(Wcur,Y); print('train turn recorded a', Atr_[:,:7].mean(0).round(2), ' edit (open fingers)', A1[:,:7].mean(0).round(2), ' |da|', np.abs(A1[:,:7]-Atr_[:,:7]).mean(0).round(2))
```