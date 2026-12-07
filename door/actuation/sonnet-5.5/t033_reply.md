HYPOTHESIS: the policy's negative velocity feedback (joint_vel and especially gripper_qvel) forms a delayed loop that self-oscillates at period ~6 in the target (15-40x more output power in that band than in training) and the wobbling arm and gripper make the handle grasp slip, so the failures concentrate on the geometrically marginal door rotations.

The counterfactual shows where the oscillation enters. Smoothing gripper_qvel alone removes 60-77% of the band power for arm joints 1, 2, 3 and 5 and for the gripper command (and about 25% for joints 0, 4 and 6); smoothing joint_vel removes 56-66% for joints 0, 4 and 6; joint_acc and gripper_qpos play almost no role. In absolute terms the band power in the target is 21 (j0), 52 (j4), 62 (j5) and 203 (gripper) against 0.6, 1.2, 2.7 and 13.9 in training. So the fix is to reduce the gain of exactly these two input pathways, by scaling their first-layer columns around zero velocity, so that states at rest (start, stall) are unchanged and only motion-induced signals are attenuated. I'll build a helper that applies such an edit to a copy of the weights and sweep the scale factors, reading the residual band power on the recorded target data, as an open-loop proxy for loop gain, together with how much the slow (non-oscillatory) part of the commands changes.

```python
import copy
def get_W(): return {k:np.array(v,dtype=np.float64) for k,v in current_weights().items()}
W_orig = get_W()
mu = np.array(NORM['obs_mean'],dtype=np.float64) if isinstance(NORM,dict) else None
var = np.array(NORM['obs_var'],dtype=np.float64); eps_n=float(NORM['epsilon']); sig=np.sqrt(var+eps_n)
print('clip_obs',NORM['clip_obs'], ' mu vel',mu[35:42].round(3),' sig vel',sig[35:42].round(3),' mu gqvel',mu[62:64].round(4),' sig gqvel',sig[62:64].round(4))
def scale_inputs(Wd, cols, s, ref_raw=0.0):
    """scale first-layer reading of raw input cols by s around raw reference value ref_raw (invariant at obs=ref_raw)."""
    Wd=copy.deepcopy(Wd)
    for c in cols:
        x_ref=(ref_raw-mu[c])/sig[c]
        Wd['W0'][:,c]=s*Wd['W0'][:,c]
        Wd['b0']=Wd['b0']+(1-s)*W_orig['W0'][:,c]*x_ref
    return Wd
def forward_clip(Wd,O):
    x,pre0,h0,pre1,h1,out=policy_forward(Wd,O.reshape(-1,64)); return np.clip(out,-1,1).reshape(O.shape[0],O.shape[1],8)
def eval_edit(Wd, label):
    base_tg=band_power(forward_clip(W_orig,O_tg)[:,seg]); 
    bp=band_power(forward_clip(Wd,O_tg)[:,seg])
    lp0=uniform_filter1d(forward_clip(W_orig,O_tg),12,axis=1); lp1=uniform_filter1d(forward_clip(Wd,O_tg),12,axis=1)
    dlow=np.abs(lp1-lp0)[:,seg,:].mean((0,1))
    dtr=np.abs(forward_clip(Wd,O_tr)-forward_clip(W_orig,O_tr))[:,:,:].mean((0,1))
    print(f'{label:34s} band ratio',(bp/base_tg).round(2),'\n{:34s} |d lowpass| tg'.format(''),dlow.round(3),' |d out| on TRAIN obs',dtr.round(3))
for s_v,s_g in [(1,1),(0.5,0.5),(0.35,0.35),(0.25,0.25),(0.15,0.15),(0.0,0.0)]:
    Wd=scale_inputs(W_orig,list(range(35,42)),s_v); Wd=scale_inputs(Wd,[62,63],s_g)
    eval_edit(Wd,f's_vel={s_v}, s_gqvel={s_g}')
```