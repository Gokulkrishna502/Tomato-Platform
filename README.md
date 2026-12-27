\## Tomato Image Validator – Evaluation Results



The Tomato AI platform includes an ONNX-based image validation model that distinguishes tomato images from non-tomato images before disease classification.



\### Test Dataset Evaluation



The validator was evaluated using 8,145 test images.



| Metric | Result |

|---|---:|

| Accuracy | 98.12% |

| Precision | 95.99% |

| Recall | 98.49% |

| F1-Score | 97.23% |

| Successfully Evaluated | 8,145 |

| Failed Images | 0 |



\### Confusion Matrix



| Actual / Predicted | Not Tomato | Tomato |

|---|---:|---:|

| Not Tomato | 5,310 | 112 |

| Tomato | 41 | 2,682 |



\### Model Information

\- Model: `tomato\_validator.onnx`

\- Input image size: 160 × 160

\- Classification threshold: 0.50

\- Runtime: ONNX Runtime



The evaluation report is available in `validator\_evaluation\_report.txt`.



\*Note: These results represent performance on the prepared test dataset. Additional real-world testing is needed to assess performance on images captured in different environments.\*
