HYPOTHESIS: The target environment applies actions 2 control steps late with a softer joint servo (kp≈25 vs 50). The latency makes the policy's high-gain velocity/acceleration feedback lightly damped (oscillation), and the softer servo adds load-dependent posture offsets, pushing the harder door placements (those with an already extended arm posture in training, q1≥0.61 at handle 1.0) past the point where the policy keeps pushing.

Across plant variations (delay 1–3, kp 20–35), F1 (velocity and acceleration inputs read at half strength) is the most robustly damped. It even improves damping in the training plant (0.71 vs 0.79). F2 (output ×2 on joints 0–3) alone is unstable in both the training and target plants. F3 (F1+F2 on joints 0–3) roughly matches the current target damping while restoring torque on the big joints. From run 11, the training twins of the 8 target-only failures already reached handle 1.0 with the most extended postures (q1 0.61–0.69 vs 0.47–0.57). The target adds ~+0.1 rad on top, so these are marginal cases that a small posture shift tips over. Now I'll implement F1 as an actual weight edit: scale the joint_vel and joint_acc columns of W0, with a b0 correction so the network reads v_eff = α·v exactly. I'll verify (i) clip saturation of those inputs is rare, (ii) the edited network's ∂a/∂v is halved and actions at zero velocity are unchanged, and (iii) how much actions change per phase on all recorded training and target states. Nothing is saved yet.

```python
m=NORM['obs_mean']; s=np.sqrt(NORM['obs_var']+NORM['epsilon']); CL=NORM['clip_obs']
vel=np.arange(35,42); acc=np.arange(42,49)
allO=np.concatenate([tr['obs'].reshape(-1,64),tg['obs'].reshape(-1,64)])
xa=(allO-m)/s
print('frac |x|>clip  vel',(np.abs(xa[:,vel])>CL).mean(0).round(4),' acc',(np.abs(xa[:,acc])>CL).mean(0).round(4))
print('vel mean/std',m[vel].round(4),s[vel].round(3)); print('acc mean/std',m[acc].round(3),s[acc].round(3))
def make_input_scale(Wbase, cols, alpha):
    W={k:v.copy() for k,v in Wbase.items()}
    cols=np.asarray(cols)
    W['b0']=W['b0']+W['W0'][:,cols]@((alpha-1.0)*m[cols]/s[cols])
    W['W0'][:,cols]=W['W0'][:,cols]*alpha
    return W
def make_out_gain(Wbase, cvec):
    W={k:v.copy() for k,v in Wbase.items()}
    cvec=np.asarray(cvec,dtype=float)
    W['W2']=W['W2']*cvec[:,None]; W['b2']=W['b2']*cvec
    return W
Worig={k:load_original(k) for k in NAMES}
WF1=make_input_scale(Worig,np.r_[vel,acc],0.5)
# verification: zero-vel/acc states give identical outputs; and output with vel*0.5 equals edited output
Xt=allO[rng.choice(len(allO),3000,replace=False)]
X0=Xt.copy(); X0[:,vel]=0; X0[:,acc]=0
print('zero vel: max |orig-F1|', np.abs(policy_forward(Worig,X0)[5]-policy_forward(WF1,X0)[5]).max())
Xh=Xt.copy(); Xh[:,vel]*=0.5; Xh[:,acc]*=0.5
print('F1(x) vs orig(x with v,acc halved): max diff', np.abs(policy_forward(WF1,Xt)[5]-policy_forward(Worig,Xh)[5]).max())
def phase_change(Wa,Wb,D,eps):
    O=D['obs'][eps]; pmk=phase_mask(O); X=O.reshape(-1,64)
    A=np.clip(policy_forward(Wa,X)[5],-1,1).reshape(O.shape[0],-1,8); B=np.clip(policy_forward(Wb,X)[5],-1,1).reshape(O.shape[0],-1,8)
    return {k:np.abs(A-B)[v].mean(0).round(3) for k,v in pmk.items()}
for name,D,eps in [('train',tr,list(range(100))),('target',tg,list(range(20)))]:
    for k,v in phase_change(Worig,WF1,D,eps).items(): print('F1',name,k,v)
```