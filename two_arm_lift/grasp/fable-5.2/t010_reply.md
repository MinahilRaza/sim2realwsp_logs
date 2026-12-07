HYPOTHESIS: In the target environment robot0's gripper set-point slews at half rate (0.1 instead of 0.2 per step); the policy's lift command for robot0's arm switches on about 10 steps after its closing starts regardless of how far the slower fingers have actually closed, so the arm rises before handle0 is clamped.

Using the fitted height Jacobian (R² 0.97-0.98 in both environments), the commanded vertical motion of robot0 in training flips from about -18 mm/step to +30 mm/step exactly when its close command saturates (offset 0 to +3). In target the same command begins to rise about 10 steps before saturation and is already positive 6 steps before, i.e. while the fingers are still open; robot1's lift command is aligned to its own (unchanged) gripper as in training. Now I must find which inputs trigger robot0's lift command, since the network has no memory. I will do input-group patching on training episodes: take the observation shortly after lift onset and the one a few steps before, swap one observation field group at a time between them, and measure the change in each robot's commanded lift. The groups whose swap moves the lift command the most are the trigger pathway; I expect robot0's finger position and/or velocity to matter if the gating is on the gripper state.

```python
W = {n: load_original(n) for n in NAMES}
def raw_out(Wd, obs):
    x,pre0,h0,pre1,h1,out = policy_forward(Wd, obs)
    return out
def lift_from_out(out):
    return 0.05*(np.clip(out[...,0:7],-1,1)@Jz0)*1000, 0.05*(np.clip(out[...,8:15],-1,1)@Jz1)*1000
# sanity: policy_forward reproduces recorded actions
o = policy_act(W, obs_tr[0]); print('repro err train', np.abs(o-act_tr[0]).max(), 'target', np.abs(policy_act(W,obs_tg[0])-act_tg[0]).max())
groups = list(fields.keys())
ok = [e for e in range(100) if full0_tr[e]>12 and full0_tr[e]<100]
res={g:[] for g in groups}; base=[]
for e in ok:
    tA=full0_tr[e]+4; tB=full0_tr[e]-5   # A lifting, B waiting
    oA=obs_tr[e,tA].copy(); oB=obs_tr[e,tB].copy()
    lA=lift_from_out(raw_out(W,oA[None]))[0][0]; lB=lift_from_out(raw_out(W,oB[None]))[0][0]
    base.append((lA,lB))
    for g in groups:
        o1=oA.copy(); o1[fields[g]]=oB[fields[g]]   # put waiting-state group into lifting obs
        o2=oB.copy(); o2[fields[g]]=oA[fields[g]]   # put lifting-state group into waiting obs
        res[g].append((lift_from_out(raw_out(W,o1[None]))[0][0]-lA, lift_from_out(raw_out(W,o2[None]))[0][0]-lB))
base=np.array(base); print('n',len(ok),'mean lift0 at A (lifting)',base[:,0].mean().round(2),'at B (waiting)',base[:,1].mean().round(2))
print('group: d(lift0) when waiting-group patched into lifting obs | when lifting-group patched into waiting obs')
for g in groups:
    r=np.array(res[g]); print(f"{g:26s} {r[:,0].mean():+7.2f}  {r[:,1].mean():+7.2f}")
```