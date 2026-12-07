HYPOTHESIS: the target environment applies a sudden disturbance (an impulse or contact event) to the arm during the approach. In ep 6 the normalised joint_acc differs by 0.94σ at step 82, after being identical to 3e-4σ at step 81, and joint_vel follows one step later. That sudden jump perturbs the policy's inputs (joint_vel and joint_acc), which it then misreads as a state in which to close the gripper early.

Next, for every matched episode, I'll find the first step where the normalised observations differ by more than 0.05σ. I'll record the eef position and g2c at that step and the sign pattern of the joint_acc jump, to see whether the event is tied to a state, a time, or a consistent direction.

```python
rows=[]; jumps=[]
for e in range(20):
    dx = np.array([normalize(O_tg[e,t])-normalize(O_tr[e,t]) for t in range(300)])
    m = np.abs(dx).max(1)
    idx = np.where(m>0.05)[0]
    t0 = int(idx[0]) if len(idx) else -1
    o = O_tr[e,t0]
    ja = dx[t0][38:45]; jv = dx[t0][31:38]
    jumps.append(np.r_[ja])
    rows.append((e, t0, round(float(m[t0]),2), round(o[47],3), np.round(o[7:10]*100,1).tolist(), round(float(o[56]*1000),1), np.round(ja,2).tolist(), np.round(jv,2).tolist()))
for r in rows: print(r)
J = np.array(jumps)
print('mean jump acc (norm units)', J.mean(0).round(2), 'std', J.std(0).round(2))
# cosine similarity between episodes' joint_acc jump vectors
Jn = J/np.linalg.norm(J,axis=1,keepdims=True)
print(np.round(Jn@Jn.T,1)[:8,:8])
```