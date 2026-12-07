HYPOTHESIS: The target delays each action by 2 control steps (with about 0.7× joint response), so the policy keeps correcting errors its two pending actions are already fixing. It overshoots and rings at 1.5–2.5 Hz in its high-gain directions, which misplaces the fingers and leaks into the gripper decision, giving early, high or off-centre grasps.

Run 65 shows the fuller anticipation is reliable. The V2 map's diagonal is consistent across states (sd mostly 0.02–0.05, max 0.085) in both phases and both environments. Its diagonal-only form reaches the same gripper-fluctuation reduction as full V2 (low-frequency power 2.06 pre / 3.30 hold vs V1's 2.70 / 4.97 and training's 1.79 / 4.91). A per-joint form is the physically cleanest. Each joint's output is divided by (1 − X_jj), where X_jj is how much that joint's own feedback would respond to the position, velocity and acceleration its two pending actions will add by the time the current action lands. It degrades gracefully under saturation: a saturated joint's own action stays saturated, while the full map's cross-joint mixing over-corrects by acting on unclipped pre-activations, which is why its direction cosine fell to 0.96. I'll build this per-joint candidate (factors about 0.66, 0.87, 0.48, 0.82, 0.63, 0.78, 0.64; gripper untouched) and run the full offline check on both environments (direction cosine, magnitude, saturation by phase, gripper unchanged). I'll also verify that the set points are preserved, i.e. the hold-phase action zero crossings are unchanged in sign. If cosines stay ≥ 0.98 and the hold-phase sign pattern is preserved, I'll save it as candidate 2.

```python
fac=1/(1-np.diag(X))
print("per-joint factors:",np.round(fac,3))
W2p=W0r.copy(); b2p=b0r.copy(); W2p[:7]=fac[:,None]*W0r[:7]; b2p[:7]=fac*b0r[:7]
Wp=dict(Worig); Wp['W2']=W2p; Wp['b2']=b2p
print("TARGET"); print(act_compare(tg,range(20),Wp).to_string())
print("TRAIN"); print(act_compare(tr,range(100),Wp).to_string())
# sign agreement of arm actions in hold (set points preserved)
sg=[]
for e in range(100):
    o=tr['obs'][e][200:]; sg.append(np.mean(np.sign(pre_out(Wp,o)[:,:7])==np.sign(pre_out(Worig,o)[:,:7])))
print("train hold sign agreement",np.mean(sg))
# per-episode spread of per-joint factors (pre & hold, target states)
fs=[]
for e in range(20):
    o=tg['obs'][e]; z=o[:,F['cube_pos']][:,2]; tl=int(np.argmax(z>0.84)) if (z>0.84).any() else 450
    for S,Jk in [(o[40:max(41,tl-15)],Jpre),(o[min(tl+20,480):499],Jhold)]:
        fs.append(1/(1-np.diag(v2_map_from(S,Jk)[1])))
fs=np.array(fs); print("per-episode factors mean",np.round(fs.mean(0),3)," sd",np.round(fs.std(0),3))
for ph,K in [('pre',Kpre),('hold',Khold)]:
    K2=tuple(np.vstack([np.diag(fac)@k[:7],k[7:]]) for k in K)
    print(ph,"a7lf target",a7_fluct(K2,mtg,1.0),"train",a7_fluct(K2,mtr,1.0))
```