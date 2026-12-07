HYPOTHESIS: The target gripper's fingers move ~2.5-3x slower, and the policy's learned arm-gripper coordination assumes fast fingers. At grasp it lifts before the fingers reach the carton (8 of 10 failures). At release it opens on the move, and the carton now takes 11-17 steps instead of ~5 to come free, so it is carried ~10 cm further and can fall past the compartment's -x edge (seeds 4 and 17).

Run 15 quantifies the release.
- Training: the open command comes with the carton near x ≈ 0.08 while the hand moves at (-6, +9) mm/step. Contact is lost a median of 5 steps later (p90 6), and the carton lands near (0.02, 0.17).
- Target: the delay is 11-17 steps (one case 6). Successes land at x -0.07 to +0.01, near the -x edge.
- In seeds 4 and 17 the hand reached the compartment late (open at carton x -0.059 and -0.039). Release came at x -0.167 and -0.143, and the carton fell off the table.

Both failure modes have one cause: arm motion is too fast relative to the slower gripper. One cause-level fix is to slow the arm's commanded motion around gripper transitions ("how strongly it acts"); another is to change when the policy closes, lifts and opens ("what it anticipates"). Scaling arm outputs only slows the arm if the pre-clip arm outputs are mostly unsaturated, so I'll measure the pre-clip magnitude distribution for each arm joint per phase in training. I'll also measure how much the gripper command flickers in each environment.

```python
def phase_masks(P, o):
    # approach (before first grasp), around grasp (+-10 of grasp onset), carry (grasp & lift), release window
    pass
Wc=current_weights()
_,_,_,_,_,pre_tr = policy_forward(Wc, tr['obs'].reshape(-1,64))
pre_tr = pre_tr.reshape(100,500,8)
Ptr = tr['phases']
grasp_on = tr['phase_first_step'][:,1]
segs={'approach':np.zeros((100,500),bool),'grasp+-8':np.zeros((100,500),bool),'carry(held,lifted)':Ptr[:,:,2],'after place':np.zeros((100,500),bool)}
for k in range(100):
    g=grasp_on[k]; p=tr['phase_first_step'][k,4]
    if g>0: segs['approach'][k,:g]=True; segs['grasp+-8'][k,max(0,g-8):g+8]=True
    if p>0: segs['after place'][k,p:p+60]=True
for n,m in segs.items():
    A=np.abs(pre_tr[m][:,:7])
    print(f'{n:20s} n={m.sum():5d} |pre| median per joint', np.median(A,0).round(2), ' frac>1:', (A>1).mean().round(2), ' frac>2.5:', (A>2.5).mean().round(2))
# gripper command flicker: fraction of sign changes of a7 per step in each env, by phase approach
def flick(a): return (np.sign(a[:,1:,7])!=np.sign(a[:,:-1,7])).mean()
print('a7 sign-change rate per step: train', flick(tr['actions']).round(3), 'target', flick(act_t).round(3))
```