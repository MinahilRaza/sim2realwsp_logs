HYPOTHESIS: The network's lift trigger is mainly a "robot0 fingers have stopped" detector on the finger-velocity input; the half-speed target gripper makes slowly closing fingers read as stopped, so the lift starts before contact; the fix is to amplify the network's reading of robot0's finger velocity — ideally only on the hidden units that feed the lift decision, to avoid altering the early approach where the finger-opening velocity also drives arm joint 2.

Uniform scaling of the qvel columns has a side effect: in steps 2-9 (fingers opening at +0.06 m/s in training) the robot0 joint-2 action shifts by −0.6…−1.3, i.e. the network also uses finger velocity as an early-approach cue; at k = 2 the target would see training-like values there, but k = 3 pushes beyond the training range. To separate the pathways, I compute per-hidden-unit counterfactuals: scaling the qvel input weights of one unit at a time (k = 3) and measuring (a) the change in robot0/robot1 lift output on the target pre-contact observations, and (b) the change in the approach-phase actions (training steps 2-9). If a subset of units carries most of (a) but little of (b), I can scale only those units' qvel weights — a targeted version of the same input-reading edit.

```python
Papp = tr['obs'][:,2:10].reshape(-1,119)  # approach opening steps
base_P = act(W,P); base_app = act(W,Papp); base_tr_pre = act(W,Ptr)
res=[]
k=3.0
for i in range(256):
    Wd={n: W[n].copy() for n in NAMES}
    for j in cols:
        Wd['b0'][i] += W['W0'][i,j]*(k-1)*mu[j]/np.sqrt(var[j]+eps)
        Wd['W0'][i,j] = k*W['W0'][i,j]
    aP=act(Wd,P); aA=act(Wd,Papp)
    dl=lift_proj(aP)-lift_proj(base_P)
    res.append(dict(unit=i, dlift_r0=dl[:,0].mean(), dlift_r1=dl[:,1].mean(), dj1=(aP[:,1]-base_P[:,1]).mean(), dapp=np.abs(aA-base_app).mean(), dapp_j2=(aA[:,2]-base_app[:,2]).mean(),
                    weff=W['W0'][i,67]-W['W0'][i,68]))
R=pd.DataFrame(res)
print('sum of per-unit dlift_r0:', R.dlift_r0.sum().round(3), ' (full edit k=3 gives', (lift_proj(act(edit_qvel(3.0),P))[:,0]-lift_proj(base_P)[:,0]).mean().round(3),')')
print('sum per-unit dapp:', R.dapp.sum().round(3), ' full:', np.abs(act(edit_qvel(3.0),Papp)-base_app).mean().round(3))
print(R.sort_values('dlift_r0').head(25).round(3).to_string())
print('units with largest approach effect:'); print(R.sort_values('dapp',ascending=False).head(12).round(3).to_string())
print('|weff| distribution:', np.percentile(np.abs(R.weff),[50,75,90,95,99]).round(3))
```