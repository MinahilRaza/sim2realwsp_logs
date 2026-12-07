HYPOTHESIS: The target's rigid contacts break the sloppy learned grasps (pop-outs, wedges, deadlocks, slow slip); the side-lying-cube freeze is caused by 5–8σ saturation of the cube-tilt inputs, and halving that pathway's gain (rather than deleting it) can unfreeze those states while keeping the policy's learned squeeze-harder response to a moderately tilting held cube.

The scan shows a usable compromise: at s=0.5 the deadlocks unfreeze (target ep15: arm commands 0.04→0.38, predicted rise +1.0 mm/step with the gripper turning to open, a7 −0.16; training side-lying deadlocks get |arm| 0.17–0.28 with upward commands) while the tilted-hold responses stay essentially original (ep1/ep2 a7>0 in 100% of steps, ep19 0.77 vs 0.80, training tilted holds 0.74 vs 0.73), whereas s≤0.2 destroys the ep1 squeeze response (0.79→0.53). I will check s=0.4 and 0.5 once more on the wedge/asymmetric episodes (ep6/16/18 must still produce lift-like commands with B), on training hold arm actions, and on the recovery phases, then replace Edit A (zeroing) by the s=0.5 scaling of W0[:,3:5], keep B and C, save, and store the result as best_4 with notes. Confirmation: ep6/16/18 predicted dz stays ≈+0.5–1.2 mm/step and training hold actions change less than with s=0.

```python
for s in [0.5,0.4]:
    Wx=tilt_scaled(s)
    msg=["s=%.1f"%s]
    for e,(ta,tb) in [(6,(300,500)),(16,(200,500)),(18,(150,400))]:
        a=policy_act(Wx,otg[e,ta:tb]); msg.append("tg%d dz %+.2f a7 %+.2f"%(e,deef(a)[:,2].mean(),a[:,7].mean()))
    a=policy_act(Wx,Hq); a0=policy_act(Worig,Hq); d=np.abs(a-a0)
    msg.append("TRAIN hold mean|da_arm| %.3f a7flip %.3f"%(d[:,:7].mean(),(np.sign(a[:,7])!=np.sign(a0[:,7])).mean()))
    a=policy_act(Wx,Rec); a0=policy_act(Worig,Rec); msg.append("recovery mean|da| %.3f a7flip %.3f"%(np.abs(a-a0).mean(),(np.sign(a[:,7])!=np.sign(a0[:,7])).mean()))
    print(" | ".join(msg))
Wx=tilt_scaled(0.0); a=policy_act(Wx,Hq); a0=policy_act(Worig,Hq); d=np.abs(a-a0); print("s=0.0 TRAIN hold mean|da_arm| %.3f a7flip %.3f"%(d[:,:7].mean(),(np.sign(a[:,7])!=np.sign(a0[:,7])).mean()))
# save s=0.5 variant (replaces A), keep B and C
W0new=load('W0').copy(); W0orig=load_original('W0'); W0new[:,3]=0.5*W0orig[:,3]; W0new[:,4]=0.5*W0orig[:,4]
save_edit('W0',W0new); W=current_weights()
print("saved; check cols 3,4 = 0.5*orig:",np.abs(load('W0')[:,3:5]-0.5*W0orig[:,3:5]).max()," cols 56,57 B intact:",np.abs(load('W0')[:,56:58]-W0AB[:,56:58]).max())
shutil.rmtree('/work/best_4',ignore_errors=True); shutil.copytree('/work/edited','/work/best_4')
with open('/work/notes.md','a') as f:
    f.write("""
## Run 64-66: Edit A revised
- Edit A (zero tilt cols) removed a useful learned response: in tilted holds (cube pitching 10-14deg while slipping in target ep1/2/19) orig a7>0 100%; with A ep1 a7 f>0 0.53 -> grip would loosen. Deadlock freeze is saturation (quat x,y 0.43-0.56 = 5-6 sigma), not the cue itself.
- Scan s on W0[:,3:5]: s=0.5 keeps holds (ep1/2 f>0 1.00, ep19 0.77 vs 0.80, train tilt>10 0.74 vs 0.73) and unfreezes tg15 (|arm| 0.04->0.38, dz +1.0, a7 -0.16), train deadlocks dz +0.15..0.27.
## EDIT A' (saved run 66): W0[:,3:5] = 0.5*original (replaces zeroing). Current edit = A' + B + C in /work/best_4.
""")
print(edited())
```