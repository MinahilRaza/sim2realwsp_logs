HYPOTHESIS: In the target environment the handle lever is about 45 mm shorter (tip ends ~20 mm before the handle site instead of 25 mm beyond it), so the policy, which aims its palm and fingers at the handle site, only catches the lever tip, slips off at about 0.8-1.0 rad of handle turn, and the latch never releases.

The large shift-vector errors are confined to failed training episodes where the handle is pushed to -0.2 rad or below; in successful episodes the handle angle stays within ±0.09 rad around the finger crossing and the error there is at most 2.6 mm (3.9 mm over the surrounding 35 steps), so no change to the shift estimate is needed. The remaining open question is the start of the episode. The edit makes the network see the arm 45 mm further out along the lever than it really is, so from the true home pose the policy starts from a virtual pose it has never seen at step 0, and the argument that the shifted trajectory reproduces training only holds once that initial offset has been absorbed. I will check how unusual the virtual start is: the distribution of the initial hand position in the handle frame over the 100 training episodes (which varies with door placement and yaw) against the same distribution moved 45 mm outward, and, with forward passes on displaced training states at several times during the reach, how strongly the original policy pulls a hand that is 15, 30 or 45 mm too far out back toward its usual path, compared with the natural spread between episodes.

```python
x0_tr = loc_tr[:, 0, :] * 1e3
print("TRAIN initial hand position in handle frame (mm rel. site): along lever mean %.1f sd %.1f range [%.1f, %.1f] | normal mean %.1f sd %.1f range [%.1f, %.1f] | up mean %.1f sd %.1f range [%.1f, %.1f]" % (
    x0_tr[:, 0].mean(), x0_tr[:, 0].std(), x0_tr[:, 0].min(), x0_tr[:, 0].max(), x0_tr[:, 1].mean(), x0_tr[:, 1].std(), x0_tr[:, 1].min(), x0_tr[:, 1].max(), x0_tr[:, 2].mean(), x0_tr[:, 2].std(), x0_tr[:, 2].min(), x0_tr[:, 2].max()))
print("  virtual start under the edit = +45 mm along lever: range [%.1f, %.1f]; fraction of episodes whose virtual start lies inside the training range: %.2f" % (x0_tr[:, 0].min() + 45, x0_tr[:, 0].max() + 45, ((x0_tr[:, 0] + 45) <= x0_tr[:, 0].max()).mean()))
# spread of along-lever hand position over episodes as the reach proceeds (how wide is the 'funnel' the policy is used to)
for t_ in [0, 5, 10, 15, 20, 25, 30, 35, 40]:
    xs = loc_tr[suc_tr, t_, 0] * 1e3; ds = np.linalg.norm(obs_trn[suc_tr, t_, 10:13], axis=1) * 1e3
    print(f"  t={t_:2d}: along-lever pos mean {xs.mean():6.1f} sd {xs.std():5.1f} range [{xs.min():6.1f},{xs.max():6.1f}] | distance to site mean {ds.mean():6.1f}")
# restoring response of ORIGINAL policy to an outward displacement d along the lever during the reach (counterfactual, all obs consistent)
print("\nORIGINAL policy: change of commanded hand motion (mm/step of joint-target offset) when the hand is displaced outward along the lever by d; components along / normal / up, and gripper change")
eps_s = np.where(suc_tr)[0][::2]
for t_ in [0, 5, 10, 15, 20, 25, 30, 35]:
    O_ = obs_trn[eps_s, t_].astype(np.float64); l_ = LEV[eps_s, t_]; n_ = NRM[eps_s, t_]; u_ = np.cross(l_, n_)
    tw0, a0_ = twist_net(Worig, O_); line = f"  t={t_:2d}:"
    for d_ in [0.015, 0.030, 0.045]:
        Oc = cf_obs(O_, d_ * l_); tw, a_ = twist_net(Worig, Oc); dv = (tw[:, :3] - tw0[:, :3]) * 1e3
        line += f" d={d_*1e3:2.0f}: ({(dv*l_).sum(1).mean():+6.1f},{(dv*n_).sum(1).mean():+5.1f},{(dv*u_).sum(1).mean():+5.1f}) grip {np.mean(a_[:,7]-a0_[:,7]):+.2f} sat {np.mean(np.abs(a_[:,:7])>0.99):.2f} |"
    print(line)
```