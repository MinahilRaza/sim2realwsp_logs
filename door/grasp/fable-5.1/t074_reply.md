HYPOTHESIS: in marginal contacts the policy's gripper command is dominated by "approach" cues (hand short of the handle in x, arm still moving) and it keeps opening the fingers instead of clamping the lever; the target's lower friction makes such marginal contacts (hand sliding down the lever) more frequent, and the loose grasp also lets the lever slide to finger 1 during the pull.

Counterfactuals show the stuck-state "open" command is driven by dx≈+0.02 (hand short of the handle) and by the joint velocities (zeroing them flips a7 from −0.29 to +0.34 in target stuck states), not by the finger set-point (f2:=0.03 makes it more negative) — i.e. the approach routine keeps running. Since the training twins that clamped early (f2→0.022 right after contact) succeeded where the target opened and slid, a robust fix is to make the policy clamp once the lever is clearly engaged (handle turning / door moving). I'll look for hidden (h1) units that are selectively active after engagement and nearly silent during the fist approach and the finger-opening window, and inspect their current readout weights to a7, to build a gate from the network's own representation.

```python
Otr=tr['obs']; Atr=tr['actions']
_,_,H0,_,H1,OUT=policy_forward(W,Otr.reshape(-1,64))
H1=H1.reshape(100,500,256); H0=H0.reshape(100,500,256)
d=np.linalg.norm(Otr[:,:,10:13],axis=2); hq=Otr[:,:,13]; hz=Otr[:,:,6]; tt=np.arange(500)[None,:].repeat(100,0)
m_fist=(tt<30); m_open=(tt>=30)&(d>0.025)&(hq<0.05)&(tt<70); m_turn=(hq>0.3)&(hq<1.3)&(hz<0.05); m_pull=(hz>0.05)&(hz<0.3); m_hold=hz>0.3
m_stuck=np.zeros_like(m_fist); 
for e in fail_tr: m_stuck[e,80:300]=True
means={k:H1[m].mean(0) for k,m in [('fist',m_fist),('open',m_open),('turn',m_turn),('pull',m_pull),('hold',m_hold),('stuck',m_stuck)]}
M=pd.DataFrame(means); M['w7']=W['W2'][7]
# engagement selectivity: active in turn & pull, silent in fist & open
sel=(M.turn.abs()>0.6)&(M.pull.abs()>0.6)&(M.fist.abs()<0.25)&(M.open.abs()<0.25)
print("units selective for engaged phases:",sel.sum()); print(M[sel].round(2).to_string())
```