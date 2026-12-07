# tool-router eval

Catalog size 120, 40 labeled turns. Machine: Darwin arm64. Tokens estimated as ceil(chars/4) over tool name+description+schema.

| Router | Recall | Hit rate | Mean tools | Mean tokens | Token save | Route p mean ms |
| --- | --- | --- | --- | --- | --- | --- |
| baseline_all | 1.000 | 1.000 | 120.0 | 4907 | 0.0% | 0.001 |
| topk_k1 | 0.863 | 0.875 | 1.0 | 41 | 99.2% | 0.040 |
| topk_k3 | 0.938 | 0.950 | 3.0 | 123 | 97.5% | 0.032 |
| topk_k5 | 0.988 | 1.000 | 5.0 | 206 | 95.8% | 0.031 |
| topk_k8 | 0.988 | 1.000 | 8.0 | 330 | 93.3% | 0.031 |
| topk_k12 | 0.988 | 1.000 | 12.0 | 492 | 90.0% | 0.033 |
| topk_k20 | 1.000 | 1.000 | 20.0 | 822 | 83.2% | 0.032 |
| topk_k40 | 1.000 | 1.000 | 40.0 | 1640 | 66.6% | 0.037 |
