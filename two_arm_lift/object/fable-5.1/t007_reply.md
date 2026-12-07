HYPOTHESIS: the target pot is ~20% larger (handles 2.8 cm higher, 1.4 cm further out); the policy's reach is not pure servoing on gripper-to-handle but partly anchored to absolute positions learned on the small pot, so the gripper descends onto/inside the bigger handle loop and is physically blocked ~2.5 cm above and ~4 cm inside the handle, where it keeps pushing (saturated joint commands, zero joint speed) and never grasps.

Robot0's joints are far from their limits (margins ≥0.3 rad) yet barely move while the policy commands saturated deltas, so the arm is contact-blocked, not limit-blocked; in the successful target episodes the grippers end within ~1 cm of the handle like in training, so the policy *can* reach the bigger pot when the approach happens to be right. To find the input pathway that misguides the approach I will do a channel-group substitution at step 0 (where arm states are identical between train and target for the same seed): replace in the target observation each pot-related group (pot_pos z, handle positions, gripper-to-handle vectors) by the training values and see which group accounts for the action difference, per action dimension. If the action change is mainly driven by the handle/pot height channels (z), that identifies the direction in W0 to adjust; if it's driven by the gripper-to-handle vectors, the policy is servoing and the problem is downstream (timing/speed).

```python
def act(obs): return policy_act(W, obs)
grp = {'pot_pos_z':[2], 'handle_xpos':list(range(7,13)), 'g2h':list(range(13,19)), 'handle_z':[9,12], 'g2h_z':[15,18], 'handle_xy':[7,8,10,11], 'g2h_xy':[13,14,16,17]}
print('mean over 20 matched seeds of |a_target - a_train| per action dim at t=0:')
d_full = np.array([act(O_tg[k,0:1])[0]-act(O_tr[s,0:1])[0] for k,s in enumerate(seeds_tg)])
print(np.round(np.abs(d_full).mean(0),3))
print('remaining |diff| when group replaced by train values:')
for g, ids in grp.items():
    rem=[]
    for k,s in enumerate(seeds_tg):
        o = O_tg[k,0].copy(); o[ids] = O_tr[s,0,ids]
        rem.append(act(o[None])[0]-act(O_tr[s,0:1])[0])
    rem=np.array(rem)
    print(f'{g:12s} mean|diff| {np.abs(rem).mean():.3f}  per-dim', np.round(np.abs(rem).mean(0),2))
# also over the first 15 steps along the TARGET trajectory: how different is the action if geometry offset is removed
def degeom(o):
    o=o.copy(); o[...,2]-=0.014; o[...,9]-=0.028; o[...,12]-=0.028; o[...,15]-=0.028; o[...,18]-=0.028
    # handles 1.4cm towards pot centre along the pot->handle direction
    for hs, gs in [(slice(7,10),slice(13,16)),(slice(10,13),slice(16,19))]:
        v = o[...,hs][...,:2]-o[...,0:2]; v = v/np.linalg.norm(v,axis=-1,keepdims=True)
        o[...,hs.start:hs.start+2] -= 0.014*v; o[...,gs.start:gs.start+2] -= 0.014*v
    return o
k=0
a_rec = act(O_tg[k,:30]); a_cf = act(degeom(O_tg[k,:30]))
print('seed0 target first 30 steps: mean |a_cf - a_rec| per dim', np.round(np.abs(a_cf-a_rec).mean(0),2))
```