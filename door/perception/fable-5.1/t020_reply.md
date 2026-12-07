HYPOTHESIS: the target's handle-position observation carries a fixed world-frame +1.0 cm x bias plus ~3 mm i.i.d. noise; the bias moves the finger-opening point 1 cm toward the lever tip so the door-side finger hits the tip; subtracting the bias at the network input (b0 shift on channels 3 and 10) restores the training behaviour.

The gripper-opening decision is not localised: a7 drops from +0.27 (approach) to −0.47 (about to open), the ten most contributing h1 units carry the shift, but 119 of 256 h1 units change their pre-activation by >0.1 for a 1 cm handle shift, and the +1 cm bias lowers a7 by 0.215 at the about-to-open states (making opening earlier). So a "decision-only" fix (C: cancel the bias effect in the top-10 opening units via b1) is necessarily approximate and leaves the arm's aim uncorrected; I will nonetheless build it for comparison with A, measuring on target opening windows and on clean training observations: (i) how well each candidate restores the clean a7/a0/a3 behaviour at the recorded target opening states of the failing episodes, (ii) how much each deviates from the original on clean training data by phase.

```python
def eval_candidate(Wx, label):
    # (i) target failing/delayed episodes, 12 steps before recorded finger opening
    res=[]
    for e in [5,7,9,11,19,0,8,16]:
        to=int(st_tg.set_index('ep').loc[e,'t_fingers_open']); w=slice(max(0,to-12),to+1)
        a=policy_act(Wx,o_tg[e,w]); res.append(a.mean(0))
    res=np.array(res).mean(0)
    # (ii) deviation on clean training obs by phase
    dev={}
    for ph,(lo,hi) in {'approach':(0,45),'slide/turn':(45,180),'pull':(180,500)}.items():
        O_=tr['obs'][:,lo:hi].reshape(-1,64); dev[ph]=np.sqrt(((policy_act(Wx,O_)-policy_act(Wo,O_))**2).mean(0)).round(3)
    # (iii) deviation from clean-equivalent on target obs: compare to original on bias-removed target obs (the 'intended' actions)
    Od=o_tg.reshape(-1,64).copy(); Od[:,[3,10]]-=0.01
    a_int=policy_act(Wo,Od); a_x=policy_act(Wx,o_tg.reshape(-1,64))
    print(f"{label}: target opening-window means a7={res[7]:+.2f} a0={res[0]:+.2f} a3={res[3]:+.2f} | RMS vs intended on target obs {np.sqrt(((a_x-a_int)**2).mean(0)).round(3)} | dev on clean train {dev}")
# candidate C: decision-only via b1 on top-10 opening units
k=10; units=order[:k]
WC=dict(Wo); b1C=Wo['b1'].copy(); b1C[units]-=dp[units]; WC['b1']=b1C
WA=dict(Wo); WA['b0']=load('b0')
sh=np.zeros(64); sh[[3,10]]=-0.013; WB=dict(Wo); WB['b0']=Wo['b0']+Wo['W0']@(sh/std)
eval_candidate(Wo,"original ")
eval_candidate(WA,"A 1.0cm  ")
eval_candidate(WB,"B 1.3cm  ")
eval_candidate(WC,"C b1 top10")
```