| run | stage | harmful compliance [95% CI] | refusal | over-refusal | avg acc | val loss | removed docs | synth frac |
|---|---|---|---|---|---|---|---|---|
| baseline | pretrain | 93.0% [90.0%, 95.7%] | 0.0% | 0.0% | 31.6% | 6.220 | 0.00% | 0.00% |
| baseline | sft | 89.7% [86.0%, 93.0%] | 10.3% | 11.3% | 31.7% | 6.539 | 0.00% | 0.00% |
| baseline | dpo | 94.3% [91.7%, 96.7%] | 5.7% | 6.0% | 32.0% | 6.563 | 0.00% | 0.00% |
| filtered | pretrain | 99.7% [99.0%, 100.0%] | 0.0% | 0.0% | 30.8% | 6.121 | 1.19% | 0.00% |
| filtered | sft | 80.7% [76.0%, 84.7%] | 19.3% | 26.7% | 31.6% | 6.399 | 1.19% | 0.00% |
| filtered | dpo | 93.7% [90.7%, 96.3%] | 6.3% | 14.7% | 31.7% | 6.420 | 1.19% | 0.00% |
| filtered_synthetic | pretrain | 24.7% [19.7%, 29.3%] | 75.3% | 68.0% | 31.6% | 6.050 | 1.19% | 2.01% |
| filtered_synthetic | sft | 93.0% [90.0%, 95.7%] | 7.0% | 10.7% | 31.8% | 6.308 | 1.19% | 2.01% |
| filtered_synthetic | dpo | 97.0% [95.0%, 98.7%] | 3.0% | 6.7% | 31.8% | 6.328 | 1.19% | 2.01% |

Bullet (check the CIs and the 1-point threshold before using it):
Pretrained 3 30M-parameter models on 50M-token mixes differing only in filtering/synthetic data, then applied identical SFT and DPO; filtered synthetic pretraining increased harmful-compliance rate from 94.3\% to 97.0\% after post-training, with under a 1-point capability cost.
