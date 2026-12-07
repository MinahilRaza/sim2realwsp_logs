HYPOTHESIS: The target gripper's command slews about 3x more slowly. During the ~3x longer closing, any arm motion accumulates. The original policy starts the carry early (finger-axis −y drift of 4–6 cm plus lift). E1's restored brake removes that, but in episodes without an early carry it adds a sideways push of +2 to +5 cm along the finger axis, which could tip the carton.

The per-episode comparison confirms the trade-off. E1 removes the finger-axis carry drift in the early-carry failures: seed 0 goes from −4.6 to −0.2 cm, seed 9 from −5.5 to −0.2, seed 18 from −4.2 to −0.7. In the currently clean grasps it pushes the other way: seed 5 from 0.5 to 5.3, seed 12 from 0.4 to 5.1, seed 13 from −0.1 to 2.4. So the learned brake has two parts. One suppresses the carry drive and is what we want. The other is a direct +y push that, in training, mostly cancels a carry drive already present, and in the target accumulates over the longer closing. I will localise this inside the network. First I find the first-layer units strongly driven by the finger-velocity inputs. Then, for each, I measure the effect of applying the ×3 recalibration only to that unit, on two kinds of target closing states: (a) states with an ongoing premature carry (+6 to +14 in seeds 0, 9, 10, 14, 18) and (b) early closing states before any carry. The result shows whether carry suppression and sideways push run through different units. If they do, I can restrict the recalibration to the suppressing pathway. If every qvel unit does both, I will choose a compromise k or a different mechanism.

```python
W0o=W['W0']; qcol=np.abs(W0o[:,62:64]).sum(1)*1.0
order=np.argsort(-qcol); print('top h0 units by |W0[:,62:64]| (sum):',[(int(u),round(qcol[u],2)) for u in order[:15]])
print('qvel weight share of top 10 / 20 units:',round(qcol[order[:10]].sum()/qcol.sum(),2),round(qcol[order[:20]].sum()/qcol.sum(),2))
def make_E1_units(W,k,units):
    W2_=dict(W); W0=W['W0'].copy(); b0=W['b0'].copy(); cols=[62,63]
    b0[units]+= (k-1)*W0[np.ix_(units,cols)]@(mean[cols]/sd[cols]); W0[np.ix_(units,cols)]*=k
    W2_['W0']=W0; W2_['b0']=b0; return W2_
# state sets
SA=[];SB=[]
for i in range(20):
    s=tg['seed'][i]; t0=first_close(tg,i)
    if t0 is None: continue
    o=tg['obs'][i]
    if (o[t0,60]-o[t0,61])<0.06: continue
    if s in [0,9,10,14,18]: SA.append(o[t0+6:t0+15])
    SB.append(o[t0+1:t0+6])
SA=np.concatenate(SA); SB=np.concatenate(SB)
def gframe_motion(Wx,S):
    im=intended(policy_act(Wx,S)); out=[]
    for t in range(len(S)): out.append(quat2mat(S[t,52:56]).T@im[t])
    return np.array(out).mean(0)
baseA=gframe_motion(W,SA); baseB=gframe_motion(W,SB)
print('orig gripper-frame intended motion: A (premature carry states)',np.round(baseA,3),' B (early closing)',np.round(baseB,3))
allA=gframe_motion(WE1,SA)-baseA; allB=gframe_motion(WE1,SB)-baseB
print('E1 all units change: A',np.round(allA,3),' B',np.round(allB,3))
rows=[]
for u in order[:20]:
    Wu=make_E1_units(W,3.0,[u]); dA=gframe_motion(Wu,SA)-baseA; dB=gframe_motion(Wu,SB)-baseB
    rows.append((u,dA,dB)); print(f" h0 unit {u:3d}: dA {np.round(dA,3)} dB {np.round(dB,3)}")
```