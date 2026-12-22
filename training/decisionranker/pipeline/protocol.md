# Round 3 validation protocol

Exploratory extension after the round 2 pilot, before seeing these new results. Use frozen Ettin-400m. No DL19/20 rows in this run. Fit calibration from calib human labels and the three losses on DL22/23. DL21 selects by mean count MAE over seeds 13,14,15, strictly better than offset and shift3, with DL21 passage Brier ≤ 1.02 times offset, answer Brier ≤ offset + .005, and seldev weak Brier ≤ 1.02 times offset. Report cutoff F1 separately. Require teachers to beat their matched human controls to credit them. Lowest eligible MAE wins, ties retain the simpler/earlier row. No winning seed or tuned blend.

Use identical qtrain pools with both answers and no normalized calibration match. G0 and candidate-attention G2 distill the 50/50 distribution for 1000 steps at batch 64. Controls are human and shuffled targets. Separate Jev/Gemini results, larger G2, expanded G0 counts and seed ensembles are diagnostics. Use the fixed one-coefficient prior on shift3. Compare small G2 to G0.

Use a fixed dense attention head with a matched human arm, Jev, Gemini and their mean on DL22/23. Checkpoints 100,300,500. The mixture is the primary teacher, single teachers are contrasts. For the heavy transfer comparison use 1024×4, 500 pretrain updates at batch 32, soft mixture vs capped labels vs scratch. Discard the count classifier. Fit fresh zero-initialized corrections at DL steps 50/100/300, body frozen through 50 then lower LR for all. Compare each against its own selected controls. Keep the heavy arm only on strict guarded improvement over simpler candidates.

One fixed E5 trial averages probabilities of the eligible mixture student and eligible mixture dense head, paired per seed. It must beat both parents. No more DL21 tuning. Use paired pointwise bootstrap validation intervals. Treat the entire selection as exploratory. The team owns the single held-out evaluation after locking the model.

## Note added 21 Dec 2026: pretraining length as run

The plan above says 500 pretraining updates. The runs used 750 updates of 32 randomly sampled pools
(`worker.py`), and the report describes the runs as executed. The plan is kept unchanged above.
