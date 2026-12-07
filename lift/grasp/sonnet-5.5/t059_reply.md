HYPOTHESIS: the target's contact physics differs and this destabilises marginal grasps. In the target the grasp more often ends in an absorbing failure state. For example, in ep 15 the fingers close completely (finger sum 0) with nothing between them and a7 stays at +0.5 forever, so the policy never reopens and retries. If this "closed on nothing" state is the main failure mode in both environments, the right fix is in how the policy reads the finger positions: it should treat closed fingers as "no cube held, reopen".

Next I'll categorise the final states of all failed or late episodes in train (9 failures) and target (3 failures). I'll look at the finger sum, a7, g2c distance, the cube height and how long the fingers stay fully closed, and also check how often a closed-on-nothing state occurs in the successful episodes and what the policy does then.

```python
def final_state(O, A, e, T0=450):
    o = O[e,T0:]; fs=(o[:,56]-o[:,57])*1000
    return dict(ep=e, fs=fs.mean().round(1), a7=A[e,T0:,7].mean().round(2), a7std=A[e,T0:,7].std().round(2),
                d=np.linalg.norm(o[:,7:10],axis=1).mean().round(3), cz=o[:,2].mean().round(3), ez=o[:,47].mean().round(3),
                armact=np.abs(A[e,T0:,:7]).mean().round(3), frac_closed=((O[e,100:,56]-O[e,100:,57])*1000<10).mean().round(2))
print('TRAIN failures'); print(pd.DataFrame([final_state(TR_O,TR_A,e) for e in range(100) if not TR_S[e]]).to_string())
print('TARGET failures'); print(pd.DataFrame([final_state(TG_O,TG_A,e) for e in range(20) if not TG_S[e]]).to_string())
# fraction of time with closed fingers (fs<10mm after step 100) in each episode, train all
fc_tr = np.array([((TR_O[e,100:,56]-TR_O[e,100:,57])*1000<10).mean() for e in range(100)])
fc_tg = np.array([((TG_O[e,100:,56]-TG_O[e,100:,57])*1000<10).mean() for e in range(20)])
print('train eps with >2% closed-on-nothing time:', [(e, round(float(fc_tr[e]),2), int(TR_S[e])) for e in range(100) if fc_tr[e]>0.02])
print('target eps with >2%:', [(e, round(float(fc_tg[e]),2), int(TG_S[e])) for e in range(20) if fc_tg[e]>0.02])
# what does the policy do (a7) when fingers are closed-on-nothing, in train/target: distribution
m_tr = ((TR_O[:,100:,56]-TR_O[:,100:,57])*1000<10); m_tg=((TG_O[:,100:,56]-TG_O[:,100:,57])*1000<10)
print('a7 when closed fingers: train mean %.2f (n=%d), target mean %.2f (n=%d)'%(TR_A[:,100:,7][m_tr].mean(), m_tr.sum(), TG_A[:,100:,7][m_tg].mean(), m_tg.sum()))
print('a7 pctiles train closed', np.percentile(TR_A[:,100:,7][m_tr],[5,25,50,75,95]).round(2))
```