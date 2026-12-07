HYPOTHESIS: The target gripper is about 3x slower in both directions: it closes at ≈0.0024 m/step and also opens at ≈0.0023 m/step, vs ≈0.007 m/step in training. The policy's fixed timing breaks at both ends. At grasp, the arm moves on before the fingers close and tips the carton. At release (seeds 4 and 17), the fingers keep holding the carton for 10+ steps after the open command while the arm sweeps in −x, so the carton is dropped past the compartment and bin edge onto the floor.

The new traces show both failure modes are caused by the slow gripper. In target seeds 4 and 17 the policy commands open at t≈222/204, right as the carton is over the compartment (x ≈ −0.04, y ≈ 0.15). The gap stays at 0.040 for about 18 more steps, though, while the hand moves to x ≈ −0.16 to −0.19. The carton then falls outside the bin (final z = 0.02). Opening in the target is linear and slow (e.g. 0.047→0.069 over 11 steps), whereas training opens ~0.007 m/step. A slow-gripper-aware fix must therefore cover release as well as grasp. Next I will look at how the training policy moves the arm around the release command, and whether the finger-velocity (opening) inputs brake the arm there as they do at grasp. I will also test whether scaling the velocity inputs ×2.5 in target seeds 4 and 17 slows the −x sweep after the open command. A clear braking effect during opening would make the single velocity-input rescaling a consistent fix for both phases. No effect means release needs a separate pathway.

```python
open_notes = """- Opening also slow in target (~0.0023 m/step linear vs ~0.007 train) (run 48).
- Seeds 4,17 failure: release command over compartment (x~-0.04), but gap stays 0.040 ~18 steps while arm sweeps -x to -0.16..-0.19 -> carton dropped outside bin (z=0.02).
- Brake (run 47): policy's intended carry motion falls with finger closing velocity: total closing vel 0->0.048->0.08->0.12 gives +y drive 0.148->0.088->0.032->0.002 cm/step. Target closing speed ~0.037-0.042 -> brake mostly released. qvel inputs x2.5 restore braking on target seeds 0,10.
"""
open('/work/notes.md','a').write(open_notes)
def first_open_after_carry(d,e):
    a7=d['actions'][e,:,7]; ph=d['phases'][e]
    c=d['phase_first_step'][e,3]
    if c<0: c=d['phase_first_step'][e,2]
    if c<0: return None
    for t in range(c,490):
        if a7[t]<-0.5 and (a7[t:t+5]<-0.3).all(): return t
    return None
# train: eef velocity around open command
rel=[]
for e in range(100):
    t=first_open_after_carry(tr,e)
    if t is None or t<15 or t>470: continue
    eef=tr['obs'][e,:,49:52]; g=tr['obs'][e,:,60]-tr['obs'][e,:,61]
    rel.append(np.r_[(eef[t-5:t+16]-eef[t-6:t+15]).ravel()*100, g[t-5:t+16]])
rel=np.array(rel); print('n train releases',len(rel))
V=rel[:,:63].reshape(len(rel),21,3); G=rel[:,63:]
for k in range(0,21,2): print(f" train t{k-5:+d}: mean eef vel cm/step {np.round(V[:,k].mean(0),2)} speed {np.linalg.norm(V[:,k],axis=1).mean():.2f} gap {G[:,k].mean():.3f}")
# counterfactual on target seeds 4,17 after open command
for s in [4,17]:
    i=int(np.where(tg['seed']==s)[0][0]); t0=first_open_after_carry(tg,i); o=tg['obs'][i,t0-2:t0+18]
    a0=intended(policy_act(W,o)); o2=o.copy(); o2[:,62:64]*=2.5; a1=intended(policy_act(W,o2))
    g=o[:,60]-o[:,61]; print(f"s{s} TG open at {t0}")
    for k in range(0,20,2): print(f"  {k-2:+d} gap{g[k]:.3f} qv{o[k,62]-o[k,63]:+.3f} orig {np.round(a0[k],2)} vel*2.5 {np.round(a1[k],2)} a7 {policy_act(W,o[k:k+1])[0,7]:+.2f}/{policy_act(W,o2[k:k+1])[0,7]:+.2f}")
```