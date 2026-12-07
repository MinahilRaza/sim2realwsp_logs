HYPOTHESIS: The target cube is larger and much heavier. While carrying, its extra weight (≈0.069 lift units) and the input-reading effects of the bigger cube (net ≈0.031 lift deficit) make the policy's height feedback (gain ≈0.15/cm) sag ~0.9 cm, so the cube ends at 0.837-0.85 instead of ~0.86.

The high-gate "approach-set" states are benign. 67 of the 72 training cases come from one failed episode (ep 86, steps 283-499, arm hovering 8 cm from the cube). The remaining few are single steps at the very moment of closing (eef at the cube, ga = +1). In the target there are only 6 such states, in eps 5 and 16 during regrasps. No first-approach state has the gate on, so the anticipation cannot interfere with reaching. I will now save E1s (anticipation = 1.452 × measured extra-weight action, gated by grasp-mode unit 125) as the current edit and keep a copy in /work/best_2. Then I will verify that the saved tensors reproduce the intended network exactly: only W2 column 125 and b2 changed, row 7 untouched. Finally I will tabulate per-episode predicted final heights for target and training under E1 and E1s. The check succeeds if the saved weights match in memory, the gripper output is identical to the original on all 60,000 recorded observations, and all grasped target episodes are predicted above 0.84 with ≥3 mm margin under E1s.

```python
for k in list(edited()): drop_edit(k)
save_edit('W2',WE1s['W2']); save_edit('b2',WE1s['b2'])
if os.path.exists('/work/best_2'): shutil.rmtree('/work/best_2')
shutil.copytree('/work/edited','/work/best_2')
Wc=current_weights()
print('edited:',edited(),' max diff vs in-memory E1s:',max(np.abs(Wc[k]-WE1s[k]).max() for k in NAMES))
dW2=Wc['W2']-W0o['W2']; print('changed W2 entries (row,col):',np.argwhere(np.abs(dW2)>0).tolist()); print('b2 change',(Wc['b2']-W0o['b2']).round(4))
Oall=np.r_[tr['obs'].reshape(-1,60),tg['obs'].reshape(-1,60)]
print('gripper output identical on all recorded obs:',np.abs(policy_act(Wc,Oall)[:,7]-policy_act(W0o,Oall)[:,7]).max())
pred=pd.DataFrame({'ep':range(20),'final_tg':mg.final,'E1':mg.final+0.0044,'E1s':mg.final+0.0064,'succ_tg':mg.succ})
print(pred.round(4).to_string(index=False))
print('target predicted final>0.843 (3mm margin): orig %d, E1 %d, E1s %d (of 20; ep2 is an approach miss)'%((pred.final_tg>0.843).sum(),(pred.E1>0.843).sum(),(pred.E1s>0.843).sum()))
print('train: final>0.84 orig %d/100'%((mt.final>0.84).sum()))
```