HYPOTHESIS: The target handle has a return spring that the training handle lacks. The policy's turning drive depends on a distributed "lever held" representation, read from the finger readings and the eef-handle offset, that the spring disrupts. Without that signal the policy pushes weakly and the lever escapes.

The gripper servo is not a simple sign integrator: positive commands close the fingers quickly (about 0.0018 m/step per finger in free space), negative commands only stop or slowly reverse the closing, and the response has lags. So steering the fingers through the gripper output would be indirect and fragile. Instead I will decompose which features of the target turning states suppress the turning drive.

First the finger readings, split into width and asymmetry. Then the eef offset relative to the handle, shifting handle_to_eef and door_to_eef together by the same per-axis amount so the observation stays geometrically consistent. Each factor is set to its matched-training value one at a time. Most of the gap following one or two physically meaningful features would make those the reading pathway to correct. If it does not, I will fall back to an output-strength edit.

```python
def with_grip(X, f1v, f2v):
    Y=X.copy(); Y[:,S('gripper_qpos')] = np.stack([f1v,f2v],1); return Y
fg1, fg2 = Xtg[:,gq][:,0], Xtg[:,gq][:,1]; fr1, fr2 = ref[:,gq][:,0], ref[:,gq][:,1]
wg, ag = fg1-fg2, fg1+fg2; wr, ar = fr1-fr2, fr1+fr2
cases = {'target as is':Xtg,
 'train width, target asym': with_grip(Xtg,(wr+ag)/2,(ag-wr)/2),
 'target width, train asym': with_grip(Xtg,(wg+ar)/2,(ar-wg)/2),
 'train width+asym (qpos only)': with_grip(Xtg,fr1,fr2)}
for k,X in cases.items(): print(f'{k:32s} strength {strength(policy_act(W0,X)).mean():.3f}')
dh = ref[:,S('handle_to_eef_pos')] - Xtg[:,S('handle_to_eef_pos')]
for ax,nm in enumerate('xyz'):
    X=Xtg.copy(); X[:,S('handle_to_eef_pos')][:,ax] += 0  # placeholder
    X[:,10+ax] += dh[:,ax]; X[:,7+ax] += dh[:,ax]
    print(f'shift rel {nm} to train  strength {strength(policy_act(W0,X)).mean():.3f}  mean shift {dh[:,ax].mean():+.3f}')
X=Xtg.copy(); X[:,10:13]+=dh; X[:,7:10]+=dh
print('shift rel xyz              strength', strength(policy_act(W0,X)).mean().round(3))
X2=with_grip(X,fr1,fr2); print('shift rel xyz + train grip  strength', strength(policy_act(W0,X2)).mean().round(3))
```