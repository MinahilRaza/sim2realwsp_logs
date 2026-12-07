HYPOTHESIS: The 1.2x larger target pot raises the handle bar and rim by 2.8 cm and moves the bar 1.4 cm outward. The policy descends feedforward to the absolute height it learned for the training pot, so it is still descending fast when the fingers reach the higher bar or rim, lands on it and stalls.

Run 51 validated the approach model well enough for short-horizon comparisons:
- Replaying recorded actions reproduces the grip-site paths to about 1 cm (both arms summed) through step 20.
- Closed-loop with the policy, the error grows to about 3 cm summed in training by step 20.
- In target, closed-loop errors jump after step 15, as expected once real contact with the bar happens.

So I'll use it only for relative comparisons of the pre-contact approach, not as an outcome predictor.

Next I'll construct the perception fix in observation space before writing it into the weights. The joint shift that raises the grip site 2.8 cm without rotating the hand comes from the 6-D FK Jacobian pseudo-inverse at the grasp configuration. Feeding the policy a perceived observation then means shifting q, cos q and sin q by the corresponding joint rotation, shifting eef, handle and pot heights, and leaving gripper_to_handle unchanged.

I'll check three things. First, that one constant joint shift gives about +2.8 cm of real lift across approach, grasp and lift configurations. Second, that the modelled target approach with perceived observations stops descending about 2.8 cm higher. Third, that this happens without losing the outward motion.

Confirmation would be predicted target approach profiles (height above bar versus radial offset) that resemble the training profiles.

```python
def fk_pose_vec(q, r):
    p,Rw = fk_full(q,r); return p, Rw
def jac6(q, r, h=1e-5):
    p0,R0 = fk_full(q[None],r); J = np.zeros((6,7))
    for j in range(7):
        dq = np.zeros(7); dq[j]=h; p1,R1 = fk_full((q+dq)[None],r)
        J[:3,j] = (p1[0]-p0[0])/h
        dR = R1[0]@R0[0].T; J[3:,j] = np.array([dR[2,1]-dR[1,2], dR[0,2]-dR[2,0], dR[1,0]-dR[0,1]])/(2*h)
    return J
QG = {}; DQ = {}
for r in (0,1):
    m = tr['phases'][...,2+r]
    QG[r] = tr['obs'][...,19+50*r:26+50*r][m].mean(0)
    J6 = jac6(QG[r], r)
    DQ[r] = np.linalg.pinv(J6) @ np.array([0,0,0.028,0,0,0])     # joint shift raising grip site 2.8 cm, no rotation
    print('robot',r,'grasp-config q', QG[r].round(3), '\n   dq for +2.8cm', DQ[r].round(4))
    # accuracy across configurations (approach steps 0-40, grasp, lift)
    qs = tr['obs'][:, ::3, 19+50*r:26+50*r].reshape(-1,7)
    p1,R1 = fk_full(qs + DQ[r], r); p0,R0 = fk_full(qs, r)
    dp = p1-p0; ang = np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n',R1,R0)-1)/2,-1,1)))
    print('   real shift over train configs: mean', dp.mean(0).round(4), 'sd', dp.std(0).round(4), 'rot deg mean', ang.mean().round(2), 'max', ang.max().round(2))
```