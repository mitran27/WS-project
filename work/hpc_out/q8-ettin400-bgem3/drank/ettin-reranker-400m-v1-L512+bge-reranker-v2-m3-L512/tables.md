# Dense candidate-aware ranking: ettin-reranker-400m-v1-L512 + bge-reranker-v2-m3-L512

nDCG@10 within the 100 official candidates (gain = grade). Fit DL22/23, select DL21, test DL19/DL20; global fusion weight 0.2. fuse-oracle = best weight per query in hindsight (upper bound). Differences: seed-averaged per query, 95% paired bootstrap.

| row | step | DL21 (sel.) | DL19 | DL20 | pooled | vs frozen-ettin-reranker-400m-v1-L512 [95% CI] | vs fuse-global [95% CI] |
|---|---|---|---|---|---|---|---|
| frozen-ettin-reranker-400m-v1-L512 | - | 0.8185 | 0.8006 | 0.7865 | 0.7927 | +0.0000 [+0.0000, +0.0000] | -0.0040 [-0.0119, +0.0037] |
| frozen-bge-reranker-v2-m3-L512 | - | 0.7905 | 0.7869 | 0.7867 | 0.7868 | -0.0059 [-0.0233, +0.0111] | -0.0099 [-0.0241, +0.0039] |
| fuse-equal | - | 0.8123 | 0.7980 | 0.7963 | 0.7970 | +0.0043 [-0.0091, +0.0172] | +0.0003 [-0.0087, +0.0086] |
| fuse-global | - | 0.8198 | 0.8040 | 0.7909 | 0.7967 | +0.0040 [-0.0037, +0.0119] | +0.0000 [+0.0000, +0.0000] |
| fuse-oracle | - | 0.8386 | 0.8253 | 0.8199 | 0.8223 | +0.0296 [+0.0208, +0.0396] | +0.0256 [+0.0189, +0.0326] |
| rank-ffn | 500 | 0.8215 | 0.8021 | 0.8045 | 0.8034 | +0.0107 [+0.0010, +0.0207] | +0.0067 [-0.0019, +0.0153] |
| rank-att | 300 | 0.8224 | 0.7984 | 0.7999 | 0.7992 | +0.0065 [-0.0039, +0.0177] | +0.0025 [-0.0047, +0.0100] |
| rank-att-ettin-reranker-400m-v1-L512only | 0 | 0.8185 | 0.8006 | 0.7865 | 0.7927 | +0.0000 [-0.0000, +0.0000] | -0.0040 [-0.0119, +0.0037] |
| rank-att-grade | 500 | 0.8252 | 0.8003 | 0.8016 | 0.8011 | +0.0083 [-0.0021, +0.0197] | +0.0044 [-0.0045, +0.0131] |
