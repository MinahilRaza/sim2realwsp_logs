HYPOTHESIS: The target gripper's command slews about 3x more slowly, so closing lasts 14+ steps. The main grasp failure is the policy starting the +y/+z carry before contact, because its finger-velocity brake sees only a third of the trained signal. Restoring the brake (E1) removes the carry onset, but because closing is longer it adds a −x/−y "counter-push" drift, and I need to check whether that drift is harmful.

The k sweep shows the trade-off. The fraction of target closings with a premature +y carry of more than 2 cm falls from 7/17 (original) to 5/17 at k = 1.5, 2/17 at k = 2 and 0/17 at k = 2.5–3. Meanwhile the predicted total hand drift rises from 3.7 to about 4.5 cm, mostly in −x/−y. The fitted arm model is biased: compared with the actual target displacements of the original policy, it over-predicts −x by about 2–3 cm. So I will correct each candidate as the actual original displacement plus the model's predicted change. Whether drift is harmful depends on its direction relative to the fingers. Drift along the finger-closing axis makes one finger hit the carton first and tip it; drift along the finger faces is mostly harmless. I will identify the finger axis from the data: at grasp onset in training, the carton centre must sit between the pads, so its offset along that axis should have the smallest spread. Then I express the bias-corrected drift for each candidate in the gripper frame and compare it with the training closing drift along the same axis. If E1's extra drift lies mainly along the finger faces, k = 3 is safe. If it lies along the closing axis, a weaker or different brake is needed.

```python
# finger axis from carton offset at grasp onset (gripper frame), train
off=[]
for e in range(100):
    gs=tr['phase_first_step'][e,1]
    if gs<0: continue
    o=tr['obs'][e]; R=quat2mat(o[gs,52:56]); off.append(R.T@(o[gs,7:10]-o[gs,49:52]))
off=np.array(off); print('gripper-frame carton offset at grasp onset: mean',np.round(off.mean(0),3),'std',np.round(off.std(0),3))
def disp_gripper(o,t0,dw):  # world disp -> gripper frame at t0
    R=quat2mat(o[t0,52:56]); return R.T@dw
# train actual closing drift in gripper frame
trg=[]
for e,t0 in closeT.items():
    o=tr['obs'][e]; g=o[:,60]-o[:,61]; v=-(o[:,62]-o[:,63])
    if g[t0]<0.06: continue
    te=t0+20
    for t in range(t0+2,t0+25):
        if v[t]<0.005 and g[t]<0.06: te=t;break
    trg.append(disp_gripper(o,t0,(o[te,49:52]-o[t0,49:52])*100))
trg=np.array(trg); print('TRAIN actual closing drift, gripper frame (cm): mean',np.round(trg.mean(0),1),'mean |.| per axis',np.round(np.abs(trg).mean(0),1))
for nm,Wx in cands.items():
    G=[]
    for i in range(20):
        t0=first_close(tg,i); o=tg['obs'][i]
        if t0 is None or (o[t0,60]-o[t0,61])<0.06: continue
        act=(o[t0+14,49:52]-o[t0,49:52])*100
        corr=act+ (drift(Wx,o[t0:t0+15],n=15)[-1]-drift(W,o[t0:t0+15],n=15)[-1])
        G.append(disp_gripper(o,t0,corr))
    G=np.array(G)
    print(f"TARGET {nm}: corrected drift t0->+14 gripper frame mean {np.round(G.mean(0),1)} mean|.| per axis {np.round(np.abs(G).mean(0),1)}")
```