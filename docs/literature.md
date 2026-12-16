# Literature Review & Practical Context

## Key References

1. **Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization*. ICISSP 2018.**
   Introduces the CIC-IDS-2017 dataset and the CICFlowMeter feature extractor, generating 80+ bidirectional flow features across five days of simulated enterprise traffic and multi-stage attacks. The authors evaluate seven classical machine learning classifiers (including Random Forest, ID3, KNN, and MLP) and highlight the importance of realistic benign background profiles. It serves as the primary benchmark foundation for our CIC-IDS-2017 experiments.

2. **Engelen, G., Rimmer, V., & Joosen, W. (2021). *Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study*. IEEE Security and Privacy Workshops (SPW / WTMC 2021).**
   Audits the original CIC-IDS-2017 release and uncovers systematic bugs in CICFlowMeter's TCP connection teardown logic, flow timeout handling, and duplicate/misattributed attack labels. The authors release `CICIDS2017_improved` with corrected flow aggregation and explicit `- Attempted` labels for unsuccessful attacks. Using this corrected release prevents our models from learning artifactual flow-termination bugs.

3. **Moustafa, N., & Slay, J. (2015). *UNSW-NB15: A Comprehensive Data Set for Network Intrusion Detection Systems*. Military Communications and Information Systems Conference (MilCIS 2015).**
   Presents the UNSW-NB15 dataset created with the IXIA PerfectStorm generator to overcome the outdated attack taxonomy of KDD99/NSL-KDD. It combines modern normal traffic with nine contemporary attack families across 49 flow, packet, content, and connection-time features extracted via Argus and Bro-IDS. It provides our second benchmark dataset and official train/test evaluation split.

4. **Sarhan, M., Layeghy, S., Moustafa, N., & Portmann, M. (2021). *NetFlow Datasets for Machine Learning-Based Network Intrusion Detection Systems*. Big Data Technologies and Applications (BDTA 2020).**
   Demonstrates that heterogeneous feature schemas across NIDS datasets (such as CIC-IDS-2017 vs. UNSW-NB15) block cross-dataset evaluation unless mapped onto a shared flow representation. The authors standardize multiple intrusion datasets into a common NetFlow feature set to benchmark cross-dataset generalization. This directly motivates our `common_features.parquet` harmonization step and `cross_cic_to_unsw` / `cross_unsw_to_cic` splits.

5. **Apruzzese, G., Laskov, P., Montes de Oca, E., Mallouli, W., Rapa, L. B., Grammatopoulos, A. V., & Di Franco, F. (2023). *The Role of Machine Learning in Cybersecurity*. Digital Threats: Research and Practice (DTRAP), 4(1).**
   Critically examines the gap between high benchmark accuracy in academic NIDS papers and real-world SOC deployment. The authors warn against spatial/temporal split leakage, spurious testbed features (such as TTL or IP/port shortcuts), and severe base-rate false-positive fatigue. Their recommendations directly shape our strict leakage assertions, temporal `cic_time` evaluation, and UNSW TTL ablation protocol.

6. **Sommer, R., & Paxson, V. (2010). *Outside the Closed World: On Using Machine Learning for Network Intrusion Detection*. IEEE Symposium on Security and Privacy (S&P 2010).**
   Analyzes why anomaly-based network intrusion detection faces unique operational challenges compared to other ML domains, including extreme class imbalance, high cost of false positives, and rapidly shifting network baselines. They emphasize evaluating detectors on unseen attack types and explaining model decisions rather than relying solely on random train/test accuracy.

7. **Arp, D., Quiring, E., Pendlebury, F., Warnecke, A., Pierazzi, F., Wressnegger, C., Cavallaro, L., & Rieck, K. (2022). *Dos and Don'ts of Machine Learning in Computer Security*. USENIX Security Symposium 2022.**
   Surveys 30 security papers and identifies ten common pitfalls, including data snooping, spurious correlations, sampling bias and inappropriate baselines. Many of them appear in intrusion detection, where identifiers or lab artifacts can leak the label and random splits mix flows from the same attack session. The paper directly supports our leakage controls: dropping IDs, IPs, ports and timestamps, deduplicating before splitting, and reporting temporal and cross-dataset splits next to the random one.

8. **Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. Advances in Neural Information Processing Systems (NeurIPS 2017).**
   Introduces SHAP, which explains a single prediction by assigning each feature its Shapley value, the average marginal contribution of that feature across feature coalitions. The authors show that SHAP unifies earlier methods such as LIME and DeepLIFT and is the only additive attribution satisfying local accuracy, missingness and consistency. We use SHAP (TreeSHAP for the tree models) for both global feature importance and the per-alert explanations shown in the dashboard.

9. **Niculescu-Mizil, A., & Caruana, R. (2005). *Predicting Good Probabilities with Supervised Learning*. International Conference on Machine Learning (ICML 2005).**
   Compares the probability estimates of ten classifier families and shows that boosted trees, random forests and SVMs produce systematically distorted probabilities, while Platt scaling and isotonic regression repair them (isotonic needs more data). It motivates calibrating our tree models before their P(attack) is shown to an analyst, and our choice between Platt and isotonic on held-out validation rows.

10. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. International Conference on Machine Learning (ICML 2017).**
   Shows that modern neural networks are often over-confident and that a single temperature parameter on the logits fixes most of it without changing predictions. It also popularised the expected calibration error (ECE) and reliability diagrams. We use temperature scaling for the multiclass models and ECE / reliability diagrams throughout the extension.

11. **Elkan, C. (2001). *The Foundations of Cost-Sensitive Learning*. International Joint Conference on Artificial Intelligence (IJCAI 2001).**
   Derives the cost-optimal decision threshold p* = c_FP / (c_FP + c_FN) for calibrated probabilities and shows how to correct probabilities for a changed class prior. In intrusion detection a missed attack costs far more than a false alarm, so we compare this Bayes threshold with the F1-optimal one and use the prior correction to undo the balanced class weights used in training.

12. **Ovadia, Y., Fertig, E., Ren, J., Nado, Z., Sculley, D., Nowozin, S., Dillon, J. V., Lakshminarayanan, B., & Snoek, J. (2019). *Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift*. Advances in Neural Information Processing Systems (NeurIPS 2019).**
   Benchmarks calibration under increasing dataset shift and finds that calibration obtained on in-distribution validation data degrades as the shift grows, for every method tested. This is the question our cross-dataset calibration test asks for network traffic: does a calibration map fitted on CIC-IDS2017 still hold on UNSW-NB15 and vice versa.

## Practical Relevance for Security Analysts
For a Security Operations Center (SOC) analyst, an intrusion detector is only useful if it catches novel attack campaigns without flooding triage queues with false alarms. Evaluating models on temporal splits (`cic_time`), cross-network transfers (`cross_cic_to_unsw`, `cross_unsw_to_cic`), and TTL-ablated features measures whether a detector relies on genuine behavioral anomalies (packet rates, byte asymmetry, flow durations) rather than memorized lab subnets or attack timestamps.