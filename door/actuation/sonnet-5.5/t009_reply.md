HYPOTHESIS: the target applies the policy's commands late and attenuated, i.e. a latency of about 2 steps and a lower effective command gain than in training.

The exact arm model fits training almost perfectly (R² 0.995 and 0.999 for joints 0 and 1). In the target, a pure delay does not reproduce the motion well (R² at most about 0.9, best at delay 2, with best-fit scales around 0.8-0.9). So the structure is more than a pure delay. I can invert the exact step model to recover the command the arm actually received at every step, and compare that "implied effective command" with the commands the policy emitted. That should show whether it is a delay, a low-pass filter, a gain, or a combination.

```python
def implied_cmd(O, joint, kp=50.0, dt=0.05):
    w=np.sqrt(kp); E=np.exp(-w*dt)
    q = O[:,:,jp][:,:,joint]; v=O[:,:,jv][:,:,joint]
    dq = q[:,1:]-q[:,:-1]
    x0 = (dq - v[:,:-1]*dt*E)/(E*(1+w*dt)-1)
    return -x0/0.05      # implied a_eff  (T-1)
np.set_printoptions(linewidth=220, suppress=True, precision=2)
for j in [0,1,2]:
    ie_tr = implied_cmd(O_tr, j); ie_tg = implied_cmd(O_tg, j)
    print('joint',j)
    print(' train  implied (mean ep, t=0..12):', ie_tr[:,:13].mean(0))
    print(' train  actual a                  :', A_tr[:,:13,j].mean(0))
    print(' target implied                   :', ie_tg[:,:13].mean(0))
    print(' target actual a                  :', A_tg[:,:13,j].mean(0))
# check ep-level implied vs shifted actual in target
j=0; ie=implied_cmd(O_tg,j)
for e in range(3):
    print('ep',e,'implied',ie[e,:14]); print('     a    ',A_tg[e,:14,j])
```