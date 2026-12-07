HYPOTHESIS: the target's pot-position sensor adds a constant +9.8 mm world-x bias plus σ ≈ 2.85 mm white noise to the five pot-derived position fields. The policy servos both hands toward the biased handle estimate (both eefs drift +7–8 mm in world x by steps 30–35, with little y/z mean shift). This systematic misplacement tips episodes in the policy's fragile region into robot0 grasp failure.

The mechanism is confirmed. Both robots' hands drift steadily in +x (robot0 +1.2 → +7.4 mm, robot1 +1.3 → +8.2 mm over steps 5–35), approaching the 9.8 mm bias, while y/z mean shifts stay at 0–3 mm. It is the expected signature of a hand-servo following a biased target. Next I will run a closed-loop-style offline check of Fix A on the actual target states. On recorded target steps 5–30, the original policy's action difference from the twin should point along the accumulated joint displacement (it causes the drift). Fix A's action difference should point against it (restoring the arm toward the training trajectory). I will compute the cosine between the action-difference vector and the joint-displacement vector (target − twin) per arm and step, for both policies. A negative cosine for Fix A means that, in closed loop, it would undo the drift.

```python
def restoring(Wx, r, steps=range(5,31)):
    ad = slice(0,7) if r==0 else slice(8,15); jp = 'robot%d_joint_pos'%r
    cos=[]
    for k in range(20):
        s=seeds[k]
        A = policy_act(Wx, O_tg[k, list(steps)])[:,ad] - tr['actions'][s, list(steps)][:,ad]
        dq = f(O_tg[k, list(steps)], jp) - f(O_tr[s, list(steps)], jp)
        for i in range(len(A)):
            n = np.linalg.norm(A[i])*np.linalg.norm(dq[i])
            if np.linalg.norm(dq[i])>1e-3 and n>0: cos.append(A[i]@dq[i]/n)
    cos=np.array(cos); return np.round([cos.mean(), np.mean(cos<0)],3), len(cos)
for nm,Wx in [('orig',W_orig),('fixA',WA),('fixB',WB)]:
    print(nm, 'robot0 [mean cos, frac restoring]', restoring(Wx,0), ' robot1', restoring(Wx,1))
```