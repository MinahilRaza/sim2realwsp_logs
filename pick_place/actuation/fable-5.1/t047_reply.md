HYPOTHESIS: the policy uses joint velocity as its cue for the gripper ("arm still moving → stay open, arm slowing → close"); in the target the arm moves ~28% slower and lags the command, so the velocity cue says "arrived" too early, the fingers close while the hand is still high and off-centre, and the carton is toppled or mis-gripped.

The ablation shows joint_vel is the dominant driver of the gripper output (zeroing it flips a7 by ~1.07 on average in both environments), while the a7 sign-flip rate during the approach is actually higher in training (0.27 vs 0.13), so chatter per se is not the problem — the states in which the policy commits to closing are. I will now (1) quantify the input sensitivities of each action output per observation group on training data (finite differences, no autograd), and (2) compare the state at the first committed close (a7>0.9 for ≥3 steps) between training and target: height above carton centre, lateral offset, and joint speed. If the target closes at larger d_z/d_xy with lower speed, and rescaling the velocity inputs by 1/0.72 moves the policy's close decision on target states back towards the training condition, the velocity-cue hypothesis is confirmed and the W0 velocity-column rescale is a justified edit.

```python
rng=np.random.default_rng(0)
O=tr['obs'][:, 30:200].reshape(-1,64); idx=rng.choice(len(O),4000,replace=False); Os=O[idx]
X=normalize(Os)
def fwd_x(x):
    h0=np.tanh(x@W['W0'].T+W['b0']); h1=np.tanh(h0@W['W1'].T+W['b1']); return h1@W['W2'].T+W['b2']
base=fwd_x(X); eps=0.1
S=np.zeros((8,64))
for j in range(64):
    xp=X.copy(); xp[:,j]+=eps; S[:,j]=np.abs(fwd_x(xp)-base).mean(0)/eps
print('mean |d out_i / d x_j| (per unit normalised input), summed over group:')
print('group'.ljust(18), ' '.join(f'a{i:d}  ' for i in range(8)))
for k,v in OBS_FIELDS.items():
    print(k.ljust(18), ' '.join(f'{S[i,v].sum():5.2f}' for i in range(8)))
# first committed close
def first_commit(a):
    pos=a[:,7]>0.9
    for t in range(len(pos)-3):
        if pos[t:t+3].all(): return t
    return -1
def state_at(o,a,e,t):
    dxy=np.linalg.norm(o[e,t,ep_pos][:2]-o[e,t,mp][:2]); dz=o[e,t,ep_pos][2]-o[e,t,mp][2]; sp=np.linalg.norm(o[e,t,jv])
    return dxy,dz,sp
rows=[]
for e in range(20):
    tt=first_commit(tr['actions'][e]); tg_t=first_commit(tg['actions'][e])
    rows.append((e,tt,)+tuple(np.round(state_at(tr['obs'],tr['actions'],e,tt),3))+(tg_t,)+tuple(np.round(state_at(tg['obs'],tg['actions'],e,tg_t),3)))
print('ep | train t dxy dz speed | target t dxy dz speed')
for r in rows: print(r)
```