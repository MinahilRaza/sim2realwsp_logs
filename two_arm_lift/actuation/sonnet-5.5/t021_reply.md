HYPOTHESIS: Robot0's joint controller is underdamped in the target (kp = 50, ζ ≈ 0.5). The policy drives several robot0 joints with saturated commands during the reach; joint 1 has pre-clip z ≈ 2.3–3.5 at every reach step. The lost damping therefore nearly doubles their cruise speed (joint 1: 0.285 vs 0.154 rad/s; all joints about 1.8× faster). Robot0 then arrives too fast and pushes or overshoots the handle.

The per-joint analysis shows the excess speed is spread over all robot0 joints. Joint 1 contributes most to the grip-site deviation (41 mm on its own at step 15), followed by joints 0, 2, 3 and 5. Because joint 1's command is saturated far beyond ±1 throughout the reach, neither output scaling nor added output damping can lower its cruise speed: the final clip absorbs both. An effective fix must therefore make the network itself command less than full effort while moving fast. In the contact-free model, the trained policy keeps joint 1 saturated through step 25. So I need to know how the real training rollouts end the approach: does the policy actively brake (z drops below 1 and the velocity reverses), or does contact with the handle stop the arm? I'll look at the recorded training and target time-courses of robot0's joint speeds and pre-clip commands over steps 0–60. Active braking in training would point to a velocity- or position-driven braking pathway I could adjust. Arm stopping only once it touches would mean the policy relies on contact, and in the target the impact arrives at twice the speed.

```python
Ztr=preclip_batch(W0,tr['obs'][:,:60]); Ztg=preclip_batch(W0,tg['obs'][:,:60])
for name,d,Z in [('train',tr,Ztr),('target',tg,Ztg)]:
    v=d['obs'][:,:60,40:47]
    print(name,'step: ', list(range(0,60,4)))
    print(' mean v j1  ', v[:,::4,1].mean(0).round(3))
    print(' mean z j1  ', Z[:,::4,1].mean(0).round(2))
    print(' speed norm ', np.linalg.norm(v,axis=2)[:,::4].mean(0).round(3))
    print(' mean d0    ', np.linalg.norm(d['obs'][:,:60,13:16],axis=2)[:,::4].mean(0).round(3))
    print(' frac sat j0-6 by window 0-20,20-40,40-60', [(np.abs(Z[:,w:w+20,0:7])>1).mean().round(2) for w in (0,20,40)])
```