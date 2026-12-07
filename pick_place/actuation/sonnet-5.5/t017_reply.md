HYPOTHESIS: the policy has a high-gain negative feedback loop through joint velocity and acceleration. With the training dynamics (no delay) it settles into a harmless period-2 chatter. With the target's 2-step delay and softer controller it becomes a large slow limit cycle, a period of about 12 steps with joint velocities of ±0.1 rad/s, and the same happens in a7.

The action traces confirm this. Training joint 0 alternates sign every step around a slow mean, so the arm barely feels it. Target joint 0 swings between -1 and +1 with a period of about 12 steps and the velocity follows. The a7 autocorrelation in the target goes negative at lags 4 to 6 (about -0.2), against +0.55 to +0.7 in training, so the gripper command oscillates slowly. To make the case quantitative, I will measure the policy's local sensitivities of the arm actions to joint_vel and joint_acc by finite-difference counterfactual passes. I will then compute the closed-loop poles of the linearised velocity loop for the training dynamics (no delay) and the target dynamics (delay 2, softer response), and see which gain makes the target loop stable.

```python
import numpy as np
np.set_printoptions(linewidth=220, suppress=True)
rng=np.random.default_rng(0)
# Jacobians by central differences on a sample of training obs (steps 10-120, all 100 eps)
Osamp=O_trall[:, 10:120].reshape(-1,64); idx=rng.choice(len(Osamp),3000,replace=False); Os=Osamp[idx]
def jac(cols, eps):
    J=np.zeros((8,len(cols)))
    for k,c in enumerate(cols):
        Op=Os.copy(); Om=Os.copy(); Op[:,c]+=eps; Om[:,c]-=eps
        d=(policy_act(W,Op)-policy_act(W,Om))/(2*eps)
        J[:,k]=d.mean(0)
    return J
Jv=jac(list(range(35,42)),0.02); Ja=jac(list(range(42,49)),0.2)
print('dA/dv (rows a0..a6,a7 ; cols joint vel 0..6) [per rad/s]'); print(np.round(Jv,2))
print('dA/dacc [per rad/s^2]'); print(np.round(Ja,3))
# saturation level of actions on these states
Pout=policy_act(W,Os); print('frac |a|>0.99:',(np.abs(Pout[:,:7])>0.99).mean().round(3))
# Linear loop poles: per-joint (diagonal part only). a_t = -(Kv + 20 Ka) v_t + 20 Ka v_{t-1}  (acc = 20 (v_t - v_{t-1})) ; Kv=-Jv_jj, Ka=-Ja_jj
def poles(Kv_eff,Ka_eff,alpha,beta,delay):
    # v_{t+1}=alpha v_t + beta*0.05 * a_{t-delay};  a_t = Jv v_t + Ja*20 (v_t - v_{t-1}) with signed gains (Kv_eff=Jv, Ka_eff=Ja)
    g0=Kv_eff+20*Ka_eff; g1=-20*Ka_eff
    n=delay+3
    # state: [v_t, v_{t-1}, ..., v_{t-n+1}]; v_{t+1}=alpha v_t + c*(g0 v_{t-delay} + g1 v_{t-delay-1})
    c=beta*0.05
    M=np.zeros((n,n)); M[0,0]+=alpha; M[0,delay]+=c*g0; M[0,delay+1]+=c*g1
    for i in range(1,n): M[i,i-1]=1
    ev=np.linalg.eigvals(M); return ev[np.argmax(np.abs(ev))]
al_tr,be_tr=0.479,1.489; al_tg,be_tg=0.625,0.767
for j in range(7):
    z_tr=poles(Jv[j,j],Ja[j,j],al_tr,be_tr,0); z_tg=poles(Jv[j,j],Ja[j,j],al_tg,be_tg,2)
    print(f'joint {j}: Jv={Jv[j,j]:+.2f} Ja={Ja[j,j]:+.3f}  dominant pole train |z|={abs(z_tr):.2f} (arg {np.angle(z_tr):.2f})   target |z|={abs(z_tg):.2f} (arg {np.angle(z_tg):.2f})')
```