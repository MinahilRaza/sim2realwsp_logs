HYPOTHESIS: the target has a 2-step action delay and about half the arm stiffness (kp ≈ 25-32 against 50); the policy's commands arrive late and under-act, the arm sags more under the handle's reaction load, and the episodes in which the fingertip ends up 5-9 mm too low slip into the policy's stall basin.

The policy reads a wide, redundant set of channels (joint angles, their sines and cosines, the quaternions, finger position, velocities), so no single input channel carries the information I would need to shift for anticipation. The anticipation edit therefore has to shift all the kinematic channels consistently, using the arm's linear lead map from joint velocity to each channel. Before designing that, I'll quantify what output gain the stiffness change calls for, using the exact arm model: the ratio of steady-state and first-step displacement per unit command between kp=25-32 and kp=50, including the delay, since the best gain depends on whether commands are saturated or small.

```python
def sim_const(kp, a=1.0, n=12, delay=0):
    v=0.0; dq=[]
    for t in range(n):
        u = 0.0 if t<delay else a*0.05
        d=step_model_g(np.array([v]), np.array([u]), kp)[0]
        vn=v_next(v,u,kp)   # v_next uses x0=-delta
        dq.append(d); v=vn
    return np.array(dq)
np.set_printoptions(linewidth=200,suppress=True,precision=5)
for kp in [50,32,25]:
    print('kp',kp,'dq per step (a=1):',-sim_const(kp,-1.0)[:8]*-1)
r50=sim_const(50,1.0)
for kp in [22,25,28,32]:
    r=sim_const(kp,1.0)
    print(f'kp {kp}: step1 ratio vs kp50 {r[0]/r50[0]:.3f}, step3 {r[2]/r50[2]:.3f}, steady {r[-1]/r50[-1]:.3f}  (steady dq {r[-1]:.5f} vs {r50[-1]:.5f}); static torque ratio {kp/50:.2f}')
# one-step proportional response of arm to a small sinusoidal/small command: low-frequency gain (command held constant, small a)
# equals steady ratio. Sag under constant external torque tau: equilibrium offset = tau/(kp)
# how often are outputs saturated in each phase (target): pre-clip |out|>1
out_tg_f = policy_forward(W,O_tg.reshape(-1,64))[5].reshape(20,500,8)
for lo,hi in [(0,60),(60,150),(150,300),(300,500)]:
    print((lo,hi),'frac |preclip|>1 (j0..6):',(np.abs(out_tg_f[:,lo:hi,:7])>1).mean((0,1)).round(2), ' mean|clipped a|', np.abs(P_tg[:,lo:hi,:7]).mean((0,1)).round(2))
```