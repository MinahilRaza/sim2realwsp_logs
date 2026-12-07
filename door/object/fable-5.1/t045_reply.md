HYPOTHESIS: The target handle resists the start of its turn (joint friction/inertia-like resistance), so after contact the lever lags; the policy then reacts to the out-of-distribution state (eef overshoot in x, handle still at 0) by pushing only half as hard and by closing the gripper, slides off the lever at ≈0.9 rad and never reaches the latch-release angle of ≈1.3 rad.

Confirmed so far: lever geometry is identical (handle z vs angle matches to 1 mm), the latch releases at 1.26–1.52 rad in both envs (the 4 target successes released at 1.26–1.52), and in the target the handle reaches only 0.75–1.1 rad in the 16 failures. The start-delay metric was noisy, so I now look directly at the moment of divergence: per matched pair, at the first step where observations differ, which fields differ (joint_acc of which joints, handle_qpos) and what the handle angular velocity is in both envs over the following 10 steps, under the same actions. I also compute eef velocity around contact in ep2 to see whether the arm is deflected rather than the lever turning. If the target handle moves markedly less per step than the training handle under identical pushes right after contact, the "harder to turn" conclusion holds; if instead the eef bounces/deflects while the handle moves equally, it is a contact/friction change.

```python
for e in range(20):
    d=np.abs(Otr[e]-Otg[e]).max(axis=1); t0=int(np.argmax(d>1e-4))
    # handle velocity over 10 steps after t0 in both
    htr=Otr[e,t0:t0+12,13]; htg=Otg[e,t0:t0+12,13]
    da=Atr[e,t0:t0+3]-Atg[e,t0:t0+3]
    print(f'ep{e:2d} t0={t0:3d} dist@t0={np.linalg.norm(Otr[e,t0,10:13]):.3f} handle TR {htr[[0,3,6,9,11]].round(3)} TG {htg[[0,3,6,9,11]].round(3)} | hinge TR {Otr[e,t0+11,6]:.3f} TG {Otg[e,t0+11,6]:.3f} | max|dA| first3 {np.abs(da).max():.2f}')
e=2
print('ep2 eef velocity (m/s) & handle vel, t=40..70')
for t in range(40,72,2):
    v1=(Otr[e,t+1,49:52]-Otr[e,t,49:52])/0.05; v2=(Otg[e,t+1,49:52]-Otg[e,t,49:52])/0.05
    print(f't={t} TR v={v1.round(2)} hdot={(Otr[e,t+1,13]-Otr[e,t,13])/0.05:+.2f} grip={Otr[e,t,60]:.3f} | TG v={v2.round(2)} hdot={(Otg[e,t+1,13]-Otg[e,t,13])/0.05:+.2f} grip={Otg[e,t,60]:.3f}  acc diff={np.abs(Otr[e,t,42:49]-Otg[e,t,42:49]).round(1)}')
```