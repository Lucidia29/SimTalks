# S62 closeout: background mesh pairwise screen
Status: SEALED / PASS_WITH_NOTES, with verified artifact_manifest.json required.
Highest claim: SYNTHETIC_FULL_HORIZON_BACKGROUND_PAIRWISE_SCREEN.

The single BG1 trajectory completed 1212000 accepted/attempted steps, 2ms, with no rejection. Background maximum spacing changed2mm to1mm against sealed S55; corner.125mm, dt1us/606 and all synthetic NH/contact/lumped-mass physics stayed fixed. No new GPU or numerical rerun was used for closeout.

Six gates180/250/500/1000/1500/2000us pass: maximum six-full-tensor RMS stress differences are1.295527/1.253537/.543292/.721909/.828951/1.201159pct (limit5pct, finer reference, no floor). At2ms impulse difference.555620pct and Py difference/initial momentum.182463pct pass2pct. Diagnostic50/100us stress maxima12.206863/6.736277pct FAIL and are retained; they were excluded prospectively from the acceptance gates.

Initial COM discrepancy6.3337e-15m passes1e-11m. All5 nonzero COM displacements pass the frozen2pct criterion; final difference3.93859e-7m versus3.23882e-5m budget.
D4:6 selected saved states,90 conservative candidate faces/540 CPU integrations; same-rule natural error3.02487e-16, continuous reaction relative7.19879e-10, nodalL1 relative4.51596e-9, actual GPU stress versus independent CPU spectral stress/E7.99603e-16. Selected-state agreement is not full-time contact accuracy.

Integer penetration upper24.497474um, relative energy drift3.93218e-11, momentum residual7.28630e-16, split3/5 observer error3.53104e-13 pass. Terminal accepted full SVD: stretches.721717..1.133490, minJ.895690; no all-time extrema claim.

GPU child45895.93s<16h; post3CPU725.92s<1200s; parent46626.92s. Owned GPU arrays1050913572B<1GiB; GPU child peakWS884408320B, peakPagefile2393714688B. All child exits0; no owned worker remains. Times are elapsed wall. Queue receipt utc is start time.
Worker frozen6310files/3012958185B; all6064 history chunk hashes verified,1212001 scalar rows,2001 stress rows. Actual Gemini first review PASS_WITH_NOTES, wording corrections independently adjudicated.

Original Biot and S50/S57/S58 failures remain FAIL_RETAINED. NH changes the original physics; real material NOT_ESTABLISHED. BG1 full2ms temporal accuracy, three-level order, combined-grid engineering stress/contact qualification, continuous extrema and restart remain NOT_ESTABLISHED. Second contact is right-censored at2ms; dynamic rejection unexercised. No efficiency ranking.

Rui's STOP_AFTER_S62 governs closure. Complete final review/seal, delete heartbeat and wait. No subsequent phase or experiment is authorized.

Actual Gemini independent result review loop-ec23f2adae1f4f4a9df6f0ec6309cbf4 and final review loop-285610e22f95491496e14c99ad267317 both PASS_WITH_NOTES. Each material finding was independently adjudicated; zero unresolved supported P0/P1. Frozen worker unchanged. Final reviewer table time labels are corrected to0/250/500/1000/1500/2000us (steps0/151500/303000/606000/909000/1212000, dt1us/606). Bernstein candidates are not proven active-face counts;50/100us are not contact-free. See review/final_adjudication.json for all source-backed wording limits.

Project autonomy stops here per Rui. No S63 or subsequent experiment. Heartbeat deletion is recorded outside this immutable stage in research/S62_STOPPED.json.
