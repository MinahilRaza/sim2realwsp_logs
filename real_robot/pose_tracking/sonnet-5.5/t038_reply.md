HYPOTHESIS: The real arm's extra lag turns the policy's velocity feedback (arm_qd, tip_vel) from damping into excitation at about 4 Hz; the real shoulder joints take less part in the cycle than a linear arm model predicts, probably because of friction or actuator limits.

When the surrogate arm is only driven by recorded commands, the policy's actions on its states ripple within about 10-30% of the recorded ones, so the arm and observation model are locally right. The closed loop still settles into a bigger cycle in which sh0, sh1 and el0 swing 3-8 times harder than on the robot, while el1 and wr1 are about right. I will measure the gain around the loop directly with the recorded data: for the recorded 4 Hz cycle, I compare for each joint the command ripple, the joint response ripple and its phase, in both environments.

```python
def band_amp_phase(sig_in, sig_out, dt, f0, win):
    # complex ratio out/in at frequency f0
    t=np.arange(len(sig_in))*dt
    w=np.hanning(len(sig_in))[:,None]
    e=np.exp(-2j*np.pi*f0*t)[:,None]
    I=((sig_in-sig_in.mean(0))*w*e).sum(0); O=((sig_out-sig_out.mean(0))*w*e).sum(0)
    return I,O
# command target from raw action (what the policy asks) -> measured joint, at the ripple frequency
res={}
for env in ('tg','tr'):
    for f0 in ([4.2] if env=='tg' else [4.2,5.0]):
        num=np.zeros(6,complex); den=np.zeros(6); 
        if env=='tg':
            for i in [1,2,5,6,9,10,13,14,17,18]:
                x=tlogs[i]; n=len(x['q']); tm=x['loop_t']-x['loop_t'][0]
                uni=np.arange(tm[100],tm[-1],0.01)
                des=CENTER+np.clip(tg['actions'][i,:n,:6],-1,1)*HALF
                # zero order hold of command, linear interpolation of position
                zoh=des[np.searchsorted(tm,uni,side='right')-1]
                q=np.stack([np.interp(uni,tm,x['q'][:,j]) for j in range(6)],1)
                I,O=band_amp_phase(zoh,q,0.01,f0,None)
                num+=O*np.conj(I); den+=np.abs(I)**2
        else:
            for i in range(100):
                n=tr['length'][i]
                if n<400: continue
                des=CENTER+np.clip(tr['actions'][i,150:400,:6],-1,1)*HALF
                q=tr['arm_q'][i,150:400]
                tm=np.arange(250)*0.02; uni=np.arange(0,tm[-1],0.01)
                zoh=des[np.searchsorted(tm,uni,side='right')-1]
                qq=np.stack([np.interp(uni,tm+0.02,q[:,j]) for j in range(6)],1)
                I,O=band_amp_phase(zoh,qq,0.01,f0,None)
                num+=O*np.conj(I); den+=np.abs(I)**2
        H=num/den
        print(env,'f',f0,'|H| action target -> joint', np.round(np.abs(H),3), '\n        phase deg', np.round(np.angle(H,deg=True),0))
```