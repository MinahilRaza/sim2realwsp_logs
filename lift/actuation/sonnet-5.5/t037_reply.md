HYPOTHESIS: the instability is concentrated in joints 6, 4, 2 and 0 (strongest mode participation), with joint 5 contributing less, so a graded gain cut (0.6 for joints 0, 2, 4, 6 and 0.8 for joint 5, leaving joints 1 and 3 and the gripper untouched) should remove the delayed-loop oscillation while preserving joint 5's role in closing.

Loop eigenvalues with the edited network: [.6,1,.6,1,.6,.8,.6] gives approach 0.899 | 0.945 (kp 25 | 35), grasp 0.945, hold 0.956 | 0.961. Joint 5 at its original gain also stabilises (0.91/0.943/0.95), but 0.8 keeps a little more margin at no real cost. I'll save this version, test kp 20–40 for all three phases, verify the unchanged channels are exactly identical on every recorded observation, and back it up as best_2.

```python
g2=np.array([0.6,1,0.6,1,0.6,0.8,0.6])
W_B=make_W(g2)
save_edit('W2',W_B['W2'].astype(W_orig['W2'].dtype)); save_edit('b2',W_B['b2'].astype(W_orig['b2'].dtype))
Wc=current_weights(); print("edited:",edited())
print("osc |eig| (target env, delay 2) by kp for final edit vs original: approach | grasp | hold")
for kp in (20,25,30,35,40):
    print(f" kp{kp}: orig",[loop_eig_W(W_orig,ph,kp) for ph in ("app","grasp","hold")],"  edited",[loop_eig_W(Wc,ph,kp) for ph in ("app","grasp","hold")])
# unchanged channels exactly identical on all recorded observations (train+target)?
allobs=np.concatenate([O_tr.reshape(-1,60),O_tg.reshape(-1,60)])
a0=np.clip(act(Wd,allobs),-1,1); a1=np.clip(act(Wc,allobs),-1,1)
print("max |delta| on joints 1,3 and gripper over all 70000 recorded obs:",np.abs(a1-a0)[:,[1,3,7]].max())
print("mean |delta| edited joints:",np.abs(a1-a0)[:,[0,2,4,5,6]].mean(0).round(3), " fraction of steps where sign of edited-joint action flips:",np.mean(np.sign(a1[:,[0,2,4,5,6]])!=np.sign(a0[:,[0,2,4,5,6]]),axis=0).round(3))
# direction preserved? correlation of edited vs original action per joint
print("corr(edited, original) per edited joint:",[round(float(np.corrcoef(a1[:,j],a0[:,j])[0,1]),3) for j in (0,2,4,5,6)])
os.makedirs('/work/best_2',exist_ok=True); shutil.copytree('/work/edited','/work/best_2',dirs_exist_ok=True)
with open('/work/notes.md','a') as f:
    f.write("""
## Edit 2 (best_2, CURRENT BEST): W2/b2 rows scaled by [0.6,1,0.6,1,0.6,0.8,0.6] for joints 0..6 (gripper row untouched). Joint 5 milder because lower mode participation (0.14/0.12) and it does the closing-phase wrist flex.
- loop (kp25|35) approach .899|.945, grasp .945|.945, hold .956|.961 (orig 1.026|1.081, .954|.993, .99|1.08).
- Evidence for oscillation->premature closing: wrist/red joint vel contributes +0.263 to a7 at trigger in target vs +0.125 in train; corr with trigger-dist excess ~0.4. Slow-osc index 0.346 vs 0.130.
""")
```