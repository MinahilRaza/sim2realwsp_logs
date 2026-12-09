HYPOTHESIS: Two mechanisms. (1) The robot's near-goal 4–5 Hz oscillation comes from the policy's velocity read-outs having too much high-frequency loop gain for the robot's command path; edit A addresses this. (2) The ~3 cm steady-state hold offset (in both environments, making goals 2 and 3 marginal) arises because during PPO training the body was free and took over part of the final error correction. With the body held fixed, that share is missing, so the arm alone under-corrects, mainly vertically.

The err5 scan shows the offset is gain-limited, not a fixed learned bias. Scaling the error read-out ×1.3 / ×1.5 / ×2 on top of A moves the commanded fingertip from 3.19 to 2.91 / 2.73 / 2.34 cm in training (98–99% of rollouts improve) and similarly on the robot goals. The robot loop's low/mid/high-band margins stay unchanged or improve slightly. Combined with the earlier finding that the vertical residual correlates with nose-up pitch (r = −0.81) and raise-height (r = +0.71) commands, a body-share explanation is plausible. Rather than picking a gain by eye, I will measure the body's share directly. At training and robot hold states I will shift the goal by δ (1 cm along x, y, z in target_b and err5 of all frames). Then I will compute (a) the commanded arm-tip displacement and (b) the fingertip displacement the commanded body change would have produced in PPO training: height 0.085 m per unit, pitch 0.18 rad and roll 0.20 rad per unit, applied as a rotation about the body origin. If the body accounts for a sizeable fraction of the response along δ, especially z, the gain needed for the arm to take over is 1/(1 − body share).

```python
def goal_shift_response(Wd, S, delta):
    S2=S.copy()
    for h in range(6):
        S2[:,F[f'hist{h}_target_b']]+=delta; S2[:,F[f'hist{h}_err5']]+=5*delta
    a0=np.clip(policy_forward(Wd,S)[-1],-3,3); a1=np.clip(policy_forward(Wd,S2)[-1],-3,3)
    f1=S[:,F['hist5_arm_q_rel'].start+6]
    th0=center+np.clip(a0[:,:6],-1,1)*half; th1=center+np.clip(a1[:,:6],-1,1)*half
    arm=np.array([fk(np.r_[th1[i],f1[i]])[0]-fk(np.r_[th0[i],f1[i]])[0] for i in range(len(S))])
    p=np.array([fk(np.r_[th0[i],f1[i]])[0] for i in range(len(S))])
    da=a1[:,6:]-a0[:,6:]
    # body-induced tip displacement (PPO mapping), only where unclipped
    lin0=(np.abs(a0[:,6:])<1)
    dpitch=0.18*da[:,0]*lin0[:,0]; droll=0.20*da[:,1]*lin0[:,1]; dh=0.085*da[:,2]*lin0[:,2]
    body=np.stack([dpitch*p[:,2], -droll*p[:,2], dh - dpitch*p[:,0] + droll*p[:,1]],1)
    u=delta/np.linalg.norm(delta)
    return arm@u, body@u
for name,S in [('TRAIN hold',S_tr[idx_tr]),('ROBOT hold',S_tg[idx_tg])]:
    for ax,dl in [('x',[0.01,0,0]),('y',[0,0.01,0]),('z',[0,0,0.01])]:
        ar,bo=goal_shift_response(W_orig,S,np.array(dl))
        print(f'{name} goal shift 1cm {ax}: arm cmd tip moves {ar.mean()*100:.2f} cm, body-induced {bo.mean()*100:.2f} cm -> body share {bo.mean()/(ar.mean()+bo.mean()):.2f}  (median per-state share {np.median(bo/(ar+bo+1e-9)):.2f})')
```