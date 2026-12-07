HYPOTHESIS: The constant +1 cm world-x offset of the target's handle_pos sensor is the main cause of failure. It biases the approach and turning set points (≈+0.3 mm/step drift that eats the gripper's x clearance) and flips the sign-driven gripper command in about 12% of approach states. The 3 mm white noise is a smaller, zero-mean secondary effect.

The clean-reconstruction check confirms Fix A does what it should. On 762 target pre-contact states with known true handle position, the original policy's systematic action error versus the clean ideal is large (a[3] +0.146, a[7] −0.153, implied eef drift +0.32 mm/step in x and +0.26 in z). Fix A reduces it to ≈0 in every output (|mean| ≤ 0.003, drift ≤ 0.01 mm/step). Action rms error drops about 3× (a[3] 0.163 → 0.048), and a[7] sign flips fall from 12.3% to 2.0%; the remainder is pure noise. For a fundamentally different alternative, I'll evaluate Fix B: ignore the corrupted handle sensor and rebuild the handle estimate from the clean door sensor. It uses handle ≈ door_pos + c0 + c1·hinge + c2·handle_qpos, the only form layer 0 can represent, with c fitted as a data model of the environment geometry from training rollouts. That removes bias and noise but leaves rotation- and nonlinearity-dependent systematic errors. First I'll fit that geometry model and measure its residuals by phase. I expect Fix B to lose to Fix A if the residual is systematic and larger than about 3 mm.

```python
Otr=o_tr.reshape(-1,64); off=Otr[:,3:6]-Otr[:,0:3]
Xf=np.c_[np.ones(len(Otr)), Otr[:,6], Otr[:,13]]
C,_,_,_=np.linalg.lstsq(Xf,off,rcond=None)   # geometry model of the environment (not of policy weights)
resid=off-Xf@C
php=phase_of(Otr)
print('model coefs (rows: const, hinge, hq):\n',C.round(4))
for p in ['approach','turn','pull']:
    m=php==p; print(p,'residual std (mm)',(resid[m].std(0)*1000).round(2),' max|.| (mm)',(np.abs(resid[m]).max(0)*1000).round(1))
# how much of the residual is per-episode constant (systematic) vs within-episode
R=resid.reshape(100,500,3); 
print('per-episode mean residual std (mm):',(R.mean(1).std(0)*1000).round(2), ' within-episode std (mm):',(R.std(1).mean(0)*1000).round(2))
```