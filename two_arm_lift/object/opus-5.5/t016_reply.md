HYPOTHESIS: The target pot's body is larger (centre +1.4 cm, handles/rim +2.8 cm and 1.4 cm further out). The policy's mostly absolute approach jams the open grippers on the handle loop, and its absolute hold height leaves the taller pot's bottom marginal at 10 cm.

Rolled closed-loop from target step 0, the free-space model tracks the recorded grip-site path to 0.4 cm (step 5) and 0.75 cm (step 10) median. By step 20 the median error is 1.2–1.9 cm, with outliers of 5–7 cm. Part of that is probably contact with the pot after step ~15, and part is closed-loop amplification of small errors. To separate the two, I'll compare open-loop replay (recorded actions fed through the model) with closed-loop replay, in both training and target data. If the open-loop errors are small, the dynamics model is sound and the closed-loop drift is policy sensitivity. In that case the model is still useful for comparing edits on the same initial states, by looking at the mean relative approach path rather than individual trajectories.

```python
def replay_open(O, A, T):
    o = O[:,0].copy(); traj=[o.copy()]
    for t in range(T):
        o = model_step(o, A[:,t], None); traj.append(o.copy())
    return np.stack(traj,1)
for nm,(O_,A__) in {'train20':(Ro,Ra),'target':(To,Ta)}.items():
    tro = replay_open(O_, A__, 25)
    trc, _ = rollout(Wo, O_[:,0], 25)
    for r in [0,1]:
        eo = np.linalg.norm(tro[:,:,54+50*r:57+50*r]-O_[:,:26,54+50*r:57+50*r],axis=-1)*100
        ec = np.linalg.norm(trc[:,:,54+50*r:57+50*r]-O_[:,:26,54+50*r:57+50*r],axis=-1)*100
        print(nm, 'robot', r, 'open-loop err median@5,10,15,20,25', [np.median(eo[:,s]).round(2) for s in [5,10,15,20,25]],
              ' closed-loop', [np.median(ec[:,s]).round(2) for s in [5,10,15,20,25]])
    # gripper error
    eg = np.abs(tro[:,:,65]-O_[:,:26,65])*100
    print('   grip0 qpos open-loop err cm', [np.median(eg[:,s]).round(3) for s in [5,10,15,20]])
```