HYPOTHESIS: The target environment has a 2-step (100 ms) action latency on all actuators plus a joint servo of roughly half stiffness (kp≈24 vs ≈44 fitted in training, critically damped kd≈10 vs ≈14). The policy's delayed, half-strength commands let the arm drift off its intended posture while pushing the lever, and it stalls at the latch.

The delayed-servo fit is clear. Training data give kp 43.7 / kd 13.8 with no delay. Target data fit best with a 2-step delay, kp 24.3, kd 10.0 (residual 0.12 vs 0.25–0.41 for delays 1 or 3), and the step duration is unchanged (0.050 s). There are two separate physical mismatches, which suggest two edit families: output-gain compensation (×≈1.8–2 on the arm rows, so each network output again commands the training torque) and delay anticipation (feed the network a velocity-based prediction of the state 2 steps ahead). To decide what matters where, I'll measure the size of each error on recorded states. For the delay: how much the original policy's action changes between obs_t and obs_{t+2} in training rollouts, by phase. For the gain: how large the actions are, given that the torque deficit equals the action itself. I'll also measure the policy's sensitivity to each input group (finite differences on normalized inputs). That shows which inputs a predictive edit would need to cover.

```python
W0r = current_weights()
def act(obs, W=None):
    W = W or current_weights(); return policy_act(W, obs)
def phase_mask(o):
    hq=np.abs(o[...,13]); hin=o[...,6]; d=np.linalg.norm(o[...,10:13],axis=-1)
    reach=(hq<0.05)&(hin<0.05); turn=(hq>=0.05)&(hin<0.1); pull=(hin>=0.1)&(hin<0.3); done=hin>=0.3
    return dict(reach=reach,turn=turn,pull=pull,open=done)
Otr=tr['obs'][tr['success']==1]; 
a_now=act(Otr[:,:-2].reshape(-1,64)).reshape(Otr.shape[0],-1,8); a_fut=act(Otr[:,2:].reshape(-1,64)).reshape(Otr.shape[0],-1,8)
pm=phase_mask(Otr[:,:-2])
print('recorded vs recomputed action max diff', np.abs(a_now-tr['actions'][tr['success']==1][:,:-2]).max())
for k,m in pm.items():
    print(k, 'n',m.sum(),' |a(t+2)-a(t)|', np.abs(a_fut-a_now)[m].mean(0).round(3), ' |a|',np.abs(a_now)[m].mean(0).round(3))
# input-group sensitivity on train turn-phase states
X=Otr[:,:-2][pm['turn']]; rng=np.random.default_rng(0); X=X[rng.choice(len(X),2000,replace=False)]
W=current_weights(); x,_,_,_,_,out=policy_forward(W,X)
sens={}
for name,sl in OBS_FIELDS.items():
    Xn=x.copy(); 
    # perturb normalized inputs by +0.1 in each dim of group, average abs change of pre-clip output
    tot=np.zeros(8)
    for i in range(sl.start,sl.stop):
        Xp=x.copy(); Xp[:,i]+=0.1
        h0=np.tanh(Xp@W['W0'].T+W['b0']); h1=np.tanh(h0@W['W1'].T+W['b1']); o2=h1@W['W2'].T+W['b2']
        tot+=np.abs(o2-out).mean(0)/0.1
    sens[name]=tot.round(2)
print(pd.DataFrame(sens).T.to_string())
```