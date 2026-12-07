HYPOTHESIS: the policy uses its free finger (finger 2 = its own gripper target read back through obs 61) as a phase memory; in the target the lagging spring-loaded lever shifts the hand slightly ahead of the lever tip and the gripper set-point toward closed, so this memory drifts into "pull" while the handle is only ~1 rad turned, the push collapses and the handle springs back.

Units 186 and 92 are robust "turning" detectors: on (>0.5) in ~90% of turn states in both environments, off in the approach and pull, insensitive to the finger state (±0.02 for fully open/closed), and in the stuck target episodes they stay on, while in training they switch off exactly when the pull starts. They are therefore a sound place to make the gripper command phase-aware without touching the arm actions: making W2[7,186] (and W2[7,92]) negative biases a7 toward "open" only while turning and toward "close" in the approach and pull. The offline check: with the edit, p(a7>0) should fall well below 0.5 in the turn phase in both environments (so the gripper target drifts to and stays at the open limit, restoring the policy's trained open-finger push), while staying >0.5 in approach steps 12-25 and in the pull; and on target turn states with fingers set to the open limit the mean a7 must be ≤ 0 (open fingers are a stable equilibrium).

```python
def edit_W2(d):  # d: dict unit->delta on W2[7,unit]
    Wd=dict(W); W2n=W['W2'].copy()
    for j,v in d.items(): W2n[7,j]+=v
    Wd['W2']=W2n; return Wd
def eval_a7(Wd,label):
    print(label)
    wins=[(0,12),(12,25),(25,40),(40,55),(55,150),(150,250),(250,500)]
    ptr=[(policy_act(Wd,o_tr[:,lo:hi].reshape(-1,64))[:,7]>0).mean().round(2) for lo,hi in wins]
    ptg=[(policy_act(Wd,o_tg[:,lo:hi].reshape(-1,64))[:,7]>0).mean().round(2) for lo,hi in wins]
    print("  p(a7>0) by window", wins); print("    train :", ptr); print("    target:", ptg)
    for nm,X in [('tr_turn',Xt),('tg_turn',Xg),('tr_pull',o_tr[pull_tr][::3]),('tg_pull',o_tg[(o_tg[:,:,6]>0.1)])]:
        a=policy_act(Wd,X)[:,7]; X2=X.copy(); X2[:,60]=0.038; X2[:,61]=-0.035; a2=policy_act(Wd,X2)[:,7]
        print(f"  {nm}: mean a7 {a.mean():+.3f} p {np.mean(a>0):.2f} | fingers open: mean a7 {a2.mean():+.3f} p {np.mean(a2>0):.2f}")
eval_a7(W,'ORIGINAL')
eval_a7(edit_W2({186:-0.5}),'EDIT A: W2[7,186] -0.5')
eval_a7(edit_W2({186:-0.4,92:-0.3}),'EDIT B: W2[7,186] -0.4, W2[7,92] -0.3')
```