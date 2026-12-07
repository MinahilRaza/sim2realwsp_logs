HYPOTHESIS: The target cube is heavier. While held it slides down in the fingers (eef height nearly unchanged, −1.2 mm, but final cube height −5.7 mm on average). The policy regulates mainly gripper height, not cube height, so the cube ends only millimetres above 0.84 m in many episodes (10% of target finals lie in 0.84-0.85 m vs 0% in 100 training episodes), and marginal grasps fail.

Final cube heights for successful holds average 0.8578 m in the target vs 0.8635 m in training. The eef holding height barely changes (0.8626 vs 0.8638), so most of the loss is the cube sitting lower in the grip, plus a few lost grasps. Two of the 17 target successes end at 0.843-0.844 m. With 200 unseen episodes, many more will fall just under the threshold. To reason about lifting in Cartesian terms, I need the local map from joint actions to gripper motion. I will fit Δeef ≈ J·Δq from the recorded held-phase steps; this is a kinematic model of the data, not a weight fit. With it I will translate the held-phase action shift (j1 −0.057, j3 +0.016, j5 +0.020) into a commanded Cartesian displacement. A mainly vertical (upward) shifted command would confirm extra payload weight and give its size relative to the training load.

```python
# local Jacobian fit in held phase (train + target pooled), Δeef = J Δq
def collect(O, tmin=150):
    dq=[];de=[];qs=[]
    for i in range(O.shape[0]):
        m = O[i,tmin:-1,2]>0.835
        q=O[i,tmin:,10:17]; e=O[i,tmin:,45:48]
        dq.append((q[1:]-q[:-1])[m]); de.append((e[1:]-e[:-1])[m]); qs.append(q[:-1][m])
    return np.concatenate(dq),np.concatenate(de),np.concatenate(qs)
dq,de,qs = collect(Otr)
J,_,_,_ = lstsq(dq, de, rcond=None); J=J.T
r2 = 1-((de-dq@J.T)**2).sum(0)/((de-de.mean(0))**2).sum(0)
print('J (3x7):\n', J.round(3), '\nR2', r2.round(4))
print('mean held q train', qs.mean(0).round(3), 'sd', qs.std(0).round(3))
dq2,de2,qs2 = collect(Otg); r2t = 1-((de2-dq2@J.T)**2).sum(0)/((de2-de2.mean(0))**2).sum(0); print('R2 on target', r2t.round(4))
# commanded cartesian displacement per step from mean held actions; held-phase action shift from run 11
dA = np.array([-0.001,-0.057,0.0,0.016,-0.001,0.020,0.001])
print('Cartesian cmd of action shift (m per unit 0.05*a):', (J@(0.05*dA)).round(5))
for nm,O,A,n in [('train',Otr,Atr,100),('target',Otg,Atg,20)]:
    us=[]
    for i in range(n):
        m=O[i,200:,2]>0.835
        if m.sum()>30: us.append(J@(0.05*A[i,200:,:7][m].mean(0)))
    us=np.array(us); print(nm,'mean commanded Cartesian offset during hold (m):', us.mean(0).round(5), 'sd', us.std(0).round(5))
```