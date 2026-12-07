HYPOTHESIS: The carton is about 3.7 cm shorter. The policy's approach is tuned to the training carton's top: its descent follows proprioception and its close onset follows arm-deceleration and finger-feedback cues, so in about half of target initial states the fingers first close above the shorter carton's top.

The gated reluctance barely affects commitment at contact. Close-to-open flips in recorded contact frames rise by only 2.7–4.6% for δ = 0.3–0.8 (training) and 1.3–3.8% (target). The sign-integrating gripper tolerates isolated open steps while squeezing. With an upright carton, open fingers never went more than about 5 cm below the top in recorded data, consistent with a palm stop. Very deep closes in the surrogate would therefore end as palm-limited grasps rather than misses. I will now implement the combined edit in the weights:
- F2 exactly in W0/b0: joint_pos bias shift; cos/sin columns mixed by the rotation of each joint angle by its offset; eef_z +3.7 cm; milk_z +1.85 cm; milk_to_eef shifted by −1.85 cm along the mean gripper-frame direction of world z.
- F1g in W2/b2: δ = 0.8 through the 7 grasp-state units.
The offline check: the edited network on raw observations should reproduce the original network applied to the remapped observations, plus the gated shift, on every recorded frame, apart from tiny deviations from the mean-direction approximation and clipped joint-7 inputs. If the maximum action difference is small (about 0.05 or less), I will save the edit.

```python
DQ=dq_mn.mean(0)*DZH/0.01
EZG=ez_g.mean(0)  # mean R^T e_z
def build_F2(W, dq=DQ, dzh=DZH, dzm=DZM):
    Wn={k:v.copy() for k,v in W.items()}
    W0=W['W0']; b0=W['b0'].copy(); W0n=W0.copy()
    for j in range(7):
        k=14+j; c=21+j; s=28+j; d=dq[j]
        b0+=W0[:,k]*d/sd[k]
        cd,sn=np.cos(d),np.sin(d)
        W0n[:,c]=W0[:,c]*cd + W0[:,s]*sn*sd[c]/sd[s]
        W0n[:,s]=-W0[:,c]*sn*sd[s]/sd[c] + W0[:,s]*cd
        b0+=W0[:,c]*(cd*mu[c]-sn*mu[s]-mu[c])/sd[c] + W0[:,s]*(cd*mu[s]+sn*mu[c]-mu[s])/sd[s]
    b0+=W0[:,51]*dzh/sd[51]+W0[:,9]*dzm/sd[9]
    drel=(dzm-dzh)*EZG
    for k in range(3): b0+=W0[:,k]*drel[k]/sd[k]
    Wn['W0']=W0n; Wn['b0']=b0; return Wn
W_F2=build_F2(Worig); W_A=make_F1g(W_F2,0.8)
allO=np.r_[Oo.reshape(-1,64),To.reshape(-1,64)]
ref=policy_forward(make_F1g(Worig,0.8),remap_h(allO,DZH,dzm=DZM))[5]
new=policy_forward(W_A,allO)[5]
d=np.abs(np.clip(new,-1,1)-np.clip(ref,-1,1))
print('edited-net vs remap-reference: max |da| per output',d.max(0).round(4),' mean',d.mean(0).round(5))
print('fraction frames with any |da|>0.05:',(d.max(1)>0.05).mean())
print('changes: W0 cols changed',np.where(np.abs(W_A['W0']-Worig['W0']).max(0)>0)[0].tolist(),' |db0| max',np.abs(W_A['b0']-Worig['b0']).max().round(4),' W2 changed entries',np.argwhere(W_A['W2']!=Worig['W2']).tolist(),' db2',(W_A['b2']-Worig['b2']).round(3))
```