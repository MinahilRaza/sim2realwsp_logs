HYPOTHESIS: The target carton is about 3.8 cm shorter, so the policy's height-blind anticipatory close lands in the gable zone. Its gripper chatter during the approach also narrows the finger gap (about 6.2 cm) below the rotated carton's diagonal (about 7.1 cm) while the fingers are already beside the shorter carton, so fingers bump the carton and trigger the early close-and-lift reflex.

The attribution answers the seed 15 question. The "stop and lift" at t = 68 is driven entirely by joint velocity, joint acceleration and gripper velocity. One finger was moving at −0.083 m/s while the other was nearly still, and the arm velocities reversed: a collision signature. The arm had hit the carton with partly closed fingers (fw 0.062). Hand height, carton position and relative pose played no role.

So this is the learned contact reflex, triggered by a finger bump. Under the gate the fingers are held fully open (about 8 cm) throughout the approach, so this bump becomes less likely. If a bump does happen above the threshold, what matters is whether the policy resumes descending once the collision transient decays. I will probe that "settled" state for every episode: joint velocity and acceleration set to zero, fingers fully open and still, at the recorded onset height and 1 cm lower. A negative intended dz under the gate means a stall resolves into further descent. A positive one means the hand would hover or retry.

```python
def settled_probe(ob_state, Wn, dz_shift=0.0):
    x_ = ob_state[None].copy()
    x_[:,O['joint_vel']] = 0; x_[:,O['joint_acc']] = 0
    x_[:,O['gripper_qpos']] = np.array([0.04,-0.04]); x_[:,O['gripper_qvel']] = 0
    if dz_shift: x_ = hand_shift_obs(x_, dz_shift, 'full')
    a_ = np.clip(policy_forward(Wn, x_)[-1],-1,1)
    return dp_q(x_[:,O['joint_pos']], a_)[0,2]*1e3, a_[0,7], x_[0,iez]-(2*x_[0,imz]-0.80)
res_=[]
for _,r_ in dfc.iterrows():
    D = tr if r_.env=='tr' else tg
    ob_state = D['obs'][int(r_.e), int(r_.t_on)]
    for sh in (0.0,-0.01):
        dzv, gv, sv = settled_probe(ob_state, WG, sh)
        res_.append(dict(env=r_.env, e=int(r_.e), shift=sh, s=sv, dz=dzv, g=gv))
dsp = pd.DataFrame(res_)
for env_ in ['tr','tg']:
    for sh in (0.0,-0.01):
        d_ = dsp[(dsp.env==env_)&(dsp.shift==sh)&(dsp.s>-0.02)]
        print(f'{env_} shift {sh}: gate-on onset states n={len(d_)}  intended dz pct10/50/90 {np.percentile(d_.dz,[10,50,90]).round(1)}  frac descending {np.mean(d_.dz<0):.2f}')
print(dsp[(dsp.env=='tg')&(dsp.shift==0.0)].round(3).to_string())
```