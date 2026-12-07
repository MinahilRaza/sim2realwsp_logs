HYPOTHESIS: The 2-step action latency and the softer servo (kp 50→25, kd 14→10) make the policy's joint-velocity/acceleration feedback too strong for the target arm, causing oscillation, slower posture correction, null-space drift, and a stall at the latch. Halving the arm's reading of joint motion restores the training dynamics. Its side effect on the gripper (earlier closing) still needs judging.

Velocity information is spread across the first layer. The units carrying the most velocity-driven arm flow carry gripper flow in almost the same proportion (top-80: 49% vs 42%; arm/gripper flow correlation 0.5), so no unit-selective edit can separate the arm's velocity reading from the gripper's. The side effect therefore has to be judged on its merits. The original policy's gripper command during the turn is close to noise (mean +0.04, sign flips nearly every step), which suggests the trained behaviour doesn't depend much on exact gripper timing. I'll test that with data: per episode (training, first 60 successes plus the 6 failures; all 20 target), I'll reconstruct the gripper command state from the recorded gripper actions (with the 2-step delay for the target). I'll check whether earlier/stronger closing before the latch (handle 0.5–0.9) is associated with success, failure, or nothing, and look at what happened in the 6 training failures.

```python
def ep_grip_state(D,eps,delay):
    C=grip_integrate(D['actions'][eps,:,7],0.25,delay=delay); O=D['obs'][eps]; out=[]
    for i,e in enumerate(eps):
        hq=np.abs(O[i,:,13]); hin=O[i,:,6]; mk=(hq>=0.5)&(hq<0.9)&(hin<0.1)
        out.append(dict(ep=e,succ=int(D['success'][e]),cmd_state=round(float(C[i][mk].mean()),2) if mk.any() else np.nan,
                        obs_w=round(float((O[i,:,60]-O[i,:,61])[mk].mean()),3) if mk.any() else np.nan, hq_max=round(hq.max(),2), hin_max=round(hin.max(),3),
                        dmin=round(np.linalg.norm(O[i,:,10:13],axis=1).min(),3)))
    return pd.DataFrame(out)
dtg=ep_grip_state(tg,list(range(20)),2)
print(dtg.groupby('succ')[['cmd_state','obs_w']].agg(['mean','std','count']))
dtr=ep_grip_state(tr,list(range(100)),0)
print(dtr.groupby('succ')[['cmd_state','obs_w']].agg(['mean','std','count']))
print('training failures:'); print(dtr[dtr.succ==0].to_string())
from scipy.stats import mannwhitneyu
print('target: MWU p cmd_state succ vs fail', mannwhitneyu(dtg[dtg.succ==1].cmd_state.dropna(), dtg[dtg.succ==0].cmd_state.dropna()).pvalue.round(3))
# within training successes: correlation between cmd_state before latch and how fast the latch is passed (t from hq 0.9 to hinge 0.1)
```