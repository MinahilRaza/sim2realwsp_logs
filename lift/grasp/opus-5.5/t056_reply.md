HYPOTHESIS: The target cube is about 3x heavier, so diagonal or edge grasps fail much more often. The target episodes then end in states the policy never leaves: a closed-empty hover (ep15) or closed on a tilted or high-gripped cube while pressing down instead of lifting (ep16, ep6). The real fix needs a better recovery or lift decision from these stalled states, not just payload compensation.

ep15 shows the closed-empty deadlock. The edge grasp on a cube yawed about 40° tilts the cube out, the fingers close fully (w = 0.001), and the arm hovers 5 cm above the cube with a7 ≈ +0.55 and uz ≈ 0 for 350 steps. In target ep0 and ep8, the same closed-empty state did trigger a re-open after the arm rose to about 0.88-0.89 m. ep16 shows the other stall: the cube is tilted 30° and gripped at w ≈ 0.055, and the policy presses down (uz ≈ -5 mm/step) for 350 steps. Fix A's +1.6 mm/step would not overcome that. I will run a counterfactual swap on the stalled states (target ep16 t = 120-400, ep6 t = 140-300). Each input group is replaced, one at a time, by its value in matched training states where the policy was closed on a cube near the table and lifting strongly (uz > 10). The groups whose swap restores a strong upward command are the ones blocking the lift. If g2c/cube-pose inputs (the "move toward the cube centre" reach pathway) dominate, the stall is caused by the reach term overriding the lift. That would point to a gated weakening of that term while gripping.

```python
groups_ = {k:OBS_FIELDS[k] for k in OBS_FIELDS}
# reference: training states closed on cube near table, lifting strongly
ref=[]
for i in range(100):
    X=Otr[i]; c=grip_c(Atr[i,:,7]); u=uz(Atr[i]) 
    w=X[:,56]-X[:,57]
    m=(w>0.04)&(w<0.06)&(X[:,2]<0.83)&(c>0.9)&(u>0.010)
    ref.append(X[m])
ref=np.concatenate(ref); print("n ref states", len(ref), "ref mean g2c_z %.4f ez %.4f"%(ref[:,9].mean(),ref[:,47].mean()))
refm=ref.mean(0)
for nm,O,i,ts in [('tg16',Otg,16,range(120,400,4)),('tg6',Otg,6,range(140,300,2))]:
    S=O[i,list(ts)]; u0=uz(policy_act(Wor,S))*1e3
    s=f"{nm}: base uz {u0.mean():+.1f} |"
    for g,sl_ in groups_.items():
        Sc=S.copy(); Sc[:,sl_]=refm[sl_]; u1=uz(policy_act(Wor,Sc))*1e3
        s+=f" {g}:{u1.mean()-u0.mean():+.1f}"
    print(s)
S=ref; u0=uz(policy_act(Wor,S))*1e3; print("ref base uz %.1f"%u0.mean())
```