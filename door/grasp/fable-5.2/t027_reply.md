HYPOTHESIS: The target gripper's finger force limit is much lower, which makes the fingers open unevenly: finger 0, the one that meets the handle, stalls while finger 1 opens freely; the policy judges the gripper's opening almost entirely from finger 1, concludes it is open, and drives the arm forward, jamming finger 0 against the handle; in the pull phase the weak gripper cannot clamp, the handle rides against finger 0 at its limit, and the policy pulls 20-30% less than in training.

The counterfactual supports a lag-based correction. If the finger 1 opening the policy sees is reduced when finger 0 lags, the commanded advance in the stuck states changes from pushing to holding or retreating (target episode 5: +33 to 0 and then -8 mm/step; episode 7: +26 to -16; episode 9 and its training twin: to about -28), while episodes without a lag are untouched; with my first gate setting only 0.9% of training steps are affected at all. Episode 14, where the lag is only about 5 mm, responds partially (+32 to +15), so the gate should switch on at a smaller lag, around 3 mm, which is still above the 1.6 mm seen in ordinary training entries. A plain re-reading from finger 0 does much less in these states. Before building this, I want to pin down the cause of the weaker pull so both effects can be handled coherently. On matched hold states of training and target twins I will transplant observation groups from the training state into the target state (finger readings, handle offset, door offset, eef pose, joints) and see which one restores the commanded pull rate.

```python
# which observation group explains the lower commanded pull in target holds?
pairs = [(e,t) for e in [0,3,8,10,16,18,19] for t in [260,320,400,480]]   # matched episodes that are open in both envs
rows = {}
def add(k,v): rows.setdefault(k,[]).append(v)
for e,t in pairs:
    A_ = Go[e,t].copy(); B_ = To[e,t].copy()
    pa = 1000*pull_rate(a_out(W,A_[None])[0]); pb = 1000*pull_rate(a_out(W,B_[None])[0])
    add('target base',pa); add('train base',pb)
    for g,sl in groups.items():
        X = A_.copy(); X[sl] = B_[sl]; add('swap '+g, 1000*pull_rate(a_out(W,X[None])[0]) - pa)
    X = A_.copy(); X[60:62]=B_[60:62]; X[62:64]=B_[62:64]; add('swap grip qpos+qvel', 1000*pull_rate(a_out(W,X[None])[0]) - pa)
    X = A_.copy(); X[60]=B_[60]; add('swap finger0 only', 1000*pull_rate(a_out(W,X[None])[0]) - pa)
    X = A_.copy(); X[61]=B_[61]; add('swap finger1 only', 1000*pull_rate(a_out(W,X[None])[0]) - pa)
    X = A_.copy(); 
    for g in ['door_to_eef','handle_to_eef']: X[groups[g]] = B_[groups[g]]
    add('swap door+handle to eef', 1000*pull_rate(a_out(W,X[None])[0]) - pa)
    X = A_.copy()
    for g in ['joint_pos','jcos','jsin','eef_pos','eef_quat','eef_quat_site']: X[groups[g]] = B_[groups[g]]
    add('swap arm pose (joints,eef)', 1000*pull_rate(a_out(W,X[None])[0]) - pa)
    X = A_.copy()
    for g in ['door_pos','handle_pos','hinge','handle_q']: X[groups[g]] = B_[groups[g]]
    add('swap door state', 1000*pull_rate(a_out(W,X[None])[0]) - pa)
print(f"target base pull {np.mean(rows['target base']):+.1f}   train base pull {np.mean(rows['train base']):+.1f}   gap {np.mean(rows['train base'])-np.mean(rows['target base']):+.1f}")
for k,v in rows.items():
    if k.startswith('swap'): print(f'   {k:28s} mean change in target pull cmd {np.mean(v):+6.1f} (sd {np.std(v):.1f})')
# handle offset in gripper frame, hold phase, both envs
for name,O,HL in [('train',To,HLt),('target',Go,HLg)]:
    m = (O[:,:,6]>0.3)&(np.arange(500)[None,:]>250)
    print(name,'hold: handle in gripper frame mean', HL[m].mean(0).round(4), ' f0', O[:,:,60][m].mean().round(4), ' f1', O[:,:,61][m].mean().round(4), ' handle_q', O[:,:,13][m].mean().round(3))
```