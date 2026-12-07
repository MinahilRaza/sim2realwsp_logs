HYPOTHESIS: The target carton is about 3.8 cm shorter (same width and floor), and the policy clamps its fingers ~5-6 cm above the reported carton centre as learned on the 16.2 cm carton, which on the shorter carton is too close to the top: the fingers pinch the tapered top, miss, or slip.

The last run failed on an array-shape bug: the flange z-axis column needs an extra dimension before concatenating. I'm repeating the forward-kinematics validation with that fixed. If the fitted grip-site offset L is about 0.2 m (flange to grip site) and the residual is a few millimetres, I can use FK Jacobians to turn joint actions into intended hand motion.

```python
A = np.concatenate([Tf[:,:3,2][:,:,None], np.tile(np.eye(3),(len(Q),1,1))],axis=2)  # (N,3,4)
Amat = A.reshape(-1,4); y = (E - Tf[:,:3,3]).reshape(-1)
sol,_,_,_ = np.linalg.lstsq(Amat, y, rcond=None)
L, base = sol[0], sol[1:]
pred = Tf[:,:3,3] + L*Tf[:,:3,2] + base
print('L',L.round(4),'base',base.round(4),'max err', np.abs(pred-E).max().round(5), 'rms', np.sqrt(((pred-E)**2).mean()).round(6))
# check against target too
Qg = otg[:,:,O['joint_pos']].reshape(-1,7); Eg = otg[:,:,O['eef_pos']].reshape(-1,3)
Tg = panda_fk(Qg); predg = Tg[:,:3,3]+L*Tg[:,:3,2]+base
print('target max err', np.abs(predg-Eg).max().round(5))
```