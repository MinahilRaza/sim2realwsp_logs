HYPOTHESIS: The oscillation comes from instantaneous velocity feedback meeting about 50 ms of extra lag, and the standing misses from position-error feedback that is too weak with the body frozen.

The two flagged rollouts do matter. With the error gain, the fingertip cuts about 4.6-6 cm inside my approximate body box at the front-right corner. No successful recorded rollout goes deeper than 1.7 cm, and a contact counts as failure. Both start with the arm swung back to the right and cross to the front-left. I will find which part of the edit causes the corner cut (low-pass, half velocity gain, or error gain), and rerun the goal-0 inverse kinematics with a valid starting guess.

```python
variants = {'original':W0orig,'D (lp+vel0.5)':Dw,'D+err1.3':E13,'D+err1.5':E15,'C (lp only)':C_['C lowpass6'],'C+err1.5':edit_err(1.5,C_['C lowpass6']),
            'orig+err1.5':edit_err(1.5,W0orig),'B (vel0.25)':C_['B vel x0.25'],'vel0.75+lp':edit_vel(0.75,0.75,edit_vel_lowpass())}
for lab,W in variants.items():
    o=simulate_tr(W, init=init_tr, idx=np.array([54,76]))
    c,_=clearance(o['Q'])
    o2=sim_tg2(W, init=init_tr, idx=np.array([54,76]))
    c2,_=clearance(o2['Q'])
    print(f"{lab:16s} clearance 54,76 train-surr {np.round(c,3)} target-surr {np.round(c2,3)}")
g0=tg['obs'][0,0,OBS_FIELDS['hist5_target_b']].astype(float)
q_pol=simulate_tr(W0orig, noise=0.0)['Q'][-1,0]
rng2=np.random.default_rng(1); sols=[]; best=9
for trial in range(40):
    x0 = np.clip(q_pol,LOW+1e-6,UP-1e-6) if trial==0 else rng2.uniform(LOW,UP)
    s=least_squares(ik_res, x0, args=(g0,), bounds=(LOW,UP))
    best=min(best,np.linalg.norm(s.fun))
    if np.linalg.norm(s.fun)<2e-3: sols.append(s.x)
print('goal0 target_b',np.round(g0,3),'IK solutions', len(sols), 'best residual', best)
if sols:
    S_=np.array(sols); d_=np.linalg.norm(S_-q_pol,axis=1); print('closest IK to policy pose', np.round(S_[np.argmin(d_)],3), '\npolicy settle pose', np.round(q_pol,3))
print('policy tip',np.round(fk_batch(np.append(q_pol,0)[None])[0],3))
```