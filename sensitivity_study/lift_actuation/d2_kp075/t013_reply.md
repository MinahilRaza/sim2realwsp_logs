HYPOTHESIS: The target's 2-step action delay plus softer arm (kp ≈ 37.5 vs 50) makes the policy's arm loop gain too high. The resulting ~9-step limit cycle wobbles the approach, triggers the gripper at random heights and opens it during hold.

The identified loop says a uniform arm gain of 0.45-0.5 is stable in all phases (p90 ≤ 1.01). The vel×2 variants push hold p90 to 1.03-1.07, so a full 1/s velocity rescaling is too aggressive and 1.5 is marginal. Uniform g keeps the motion direction in grasp (cos 0.92) but not in approach (0.86-0.89). Smaller rows for joints 1 and 3 raise approach cos to 0.93 but lower grasp cos to 0.78-0.83. The remaining risk is the grasp decision: with slowed motion the arm could hover or turn up at z ≈ -3 mm before the gripper closes. Next, at time-scaled training states, I tabulate by z bin the fraction of close commands and vz for a few candidates, and the gripper command at hold states with vel/acc reduced or zeroed (smooth motion). A good candidate closes by z ≈ -10, keeps descending until then, and has a negative gripper command in almost no hold states.

```python
def table(Wc,s):
    out=[]
    for lo,hi in [(-40,-30),(-30,-20),(-20,-15),(-15,-10),(-10,-5),(-5,0),(0,10)]:
        q=pre&(z*1e3>=lo)&(z*1e3<hi); X=set_vel(T_[q],s); g_=policy_forward(Wc,X)[5][:,7]
        out.append('%4d: %.2f/%.2f vz%+.2f'%(lo,(g_>0).mean(),g_.mean(),vz(Wc,X).mean()))
    return ' '.join(out)
print('entries: zbin: frac cmd>0 / mean cmd, vz mm/step(target steady state)')
print('orig, train s=1    ',table(Wo,1.))
sel={'u.45':cand['u0.45'],'u.5':cand['u0.50'],'p.5/.3/.4':cand['p.5/.3/.4'],'u.45 velx1.5':cand['u.45 velx1.5'],'p velx1.5':cand['p.5/.3/.4 velx1.5']}
for s in (.5,.35):
    for c,Wc in sel.items(): print('%-13s s=%.2f '%(c,s),table(Wc,s))
# hold: gripper command with vel/acc at 1, .5, 0 times the recorded values, train and target hold states
def holdgrip(Wc,Ob):
    X=Ob[:,:][Ob[:,:,2]>.84][::10]; r=[]
    for s in (1,.5,0):
        g_=policy_forward(Wc,set_vel(X,s))[5][:,7]; r.append('s%.1f frac<0 %.3f mean %.2f p10 %.2f'%(s,(g_<0).mean(),g_.mean(),np.percentile(g_,10)))
    return ' | '.join(r)
for c,Wc in {'orig':Wo,**sel}.items(): print('%-13s hold train: %s'%(c,holdgrip(Wc,tr['obs']))); print('              hold target: %s'%holdgrip(Wc,ta['obs']))
```