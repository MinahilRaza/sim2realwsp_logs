HYPOTHESIS: The target cube is about 3x heavier, and the policy's torque-like joint commands (set by the impedance-plus-gravity-compensation setup) under-supply lift effort. This produces stalled or late lift-offs (target ep6, ep0, ep8, ep18), and possibly grasp failures in ep15 and ep16 that start from the same weakness.

The source code clarifies the alternatives. Fix B multiplies the whole pitch-joint output rows (j1, j3, j5) by k, which changes behaviour in every phase including the approach. tilt0 zeroes the cube-quaternion x and y inputs, which badly disturbs reaching. Both are therefore much less targeted than Fix A. Since all target failures are "never lifted", I now need to see the lift-off attempts in detail. For target episodes 0, 6, 8, 15, 16 and 18 I will print timelines of cube height, gripper height, finger width, distance, gripper command and vertical command, under both the original and the Fix A policy. If Fix A raises the vertical command substantially exactly where ep6 stalls, and in the slow lift-offs, that supports it. If ep15 and ep16 fail before any lift is attempted (approach or grasp geometry), they need a different explanation.

```python
assert all(np.array_equal(WA[k], current_weights()[k]) for k in NAMES)
def timeline(O, A, i, Ws, step=20, t0=0, t1=500):
    X = O[i]; cz=X[:,2]; ez=X[:,47]; w=X[:,56]-X[:,57]; d=np.linalg.norm(X[:,7:10],axis=1)
    a_or = policy_act(Wor, X); a_fx = policy_act(Ws, X)
    print(f"ep{i}: t   cz     ez     w      d     a7   uz_rec  uz_or  uz_fx (mm/step)")
    for t in range(t0, t1, step):
        print(f"  {t:3d} {cz[t]:.3f} {ez[t]:.3f} {w[t]:.4f} {d[t]:.3f} {A[i,t,7]:+.2f} {uz(A[i,t:t+1])[0]*1e3:+6.2f} {uz(a_or[t:t+1])[0]*1e3:+6.2f} {uz(a_fx[t:t+1])[0]*1e3:+6.2f}")
for i in [6]:
    print("TARGET"); timeline(Otg, Atg, i, WA, step=10, t0=0, t1=300)
    print("TRAIN matched"); timeline(Otr, Atr, i, WA, step=10, t0=0, t1=150)
```