HYPOTHESIS: The target cube is about 3x heavier. With grip force saturated, diagonal or edge grasps slip out, and grasps that start lifting stall on the table (ep6, ep16) because the policy's weak, chattering lift command cannot raise the heavier cube. The resulting stalls and deadlocks are what make target episodes fail.

The width sweep rules out a finger-width recovery trigger. In the ep15 deadlock and the training closed-empty deadlocks, a7 stays positive (+0.54 to +1.00) at every hypothetical opening and even rises as the fingers open. The successful re-opens in target ep0 and ep8 come from a7 ≈ 0 regardless of width. A width-gated "open" bias would therefore just make the gripper hover half-open, so I drop that idea. The stall-on-table mode (ep6, ep16) is the other route to "never lifted". I will count, in both environments, the episodes and steps where the gripper is closed on the cube (w 0.03-0.065) while the cube stays near the table (cz < 0.832) for 40 or more consecutive steps. For each such stall I will record the mean vertical command, the share of it driven by the joint-acceleration inputs, and how the stall ended. If stalls are much more common and longer in the target than in training, they are a target-specific consequence of the heavier cube and become the next repair target. If they are equally frequent, they are a pre-existing weakness and the payload compensation stays the main lever.

```python
def stalls(O,A,E,minlen=40):
    out=[]
    for i in E:
        X=O[i]; w_=X[:,56]-X[:,57]; m=(w_>0.03)&(w_<0.065)&(X[:,2]<0.832)&(grip_c(A[i,:,7])>0.5)
        for (a_,b_) in intervals(m):
            if b_-a_>=minlen:
                S=X[a_:b_]; u0=uz(policy_act(Wor,S))*1e3
                Sc=S.copy(); Sc[:,38:45]=NORM['obs_mean'][38:45]; u1=uz(policy_act(Wor,Sc))*1e3
                end='lifted' if b_<500 and X[min(b_+5,499),2]>0.832 else ('released' if b_<500 else 'episode end')
                out.append((i,a_,b_,b_-a_,u0.mean(),u1.mean(),X[a_:b_,9].mean(),tilt_deg(X[a_:b_,3:7]).mean(),abs(relyaw_series(X)[a_]),end))
    return pd.DataFrame(out,columns=['ep','t0','t1','len','uz','uz_noacc','g2cz','tilt','relyaw','end'])
st_tr=stalls(Otr,Atr,range(100)); st_tg=stalls(Otg,Atg,range(20))
print("TRAIN stalls (100 eps):"); print(st_tr.round(3).to_string())
print("TARGET stalls (20 eps):"); print(st_tg.round(3).to_string())
print("stall steps per episode: train %.1f  target %.1f"%(st_tr.len.sum()/100, st_tg.len.sum()/20))
```