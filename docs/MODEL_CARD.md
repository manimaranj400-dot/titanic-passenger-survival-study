# Titanic Survival Prediction — Model Card

## Overview
- **Dataset Split:** 80% Train (960 passengers) / 20% Test (240 passengers), seed `42`
- **Features Used:** 17 standardized demographic, class, family, fare, cabin, title & port features
- **Positive Class (`Survived = 1`):** **38.5%**
- **Implementation:** Pure NumPy + Pandas (zero external ML binary dependencies)

## Model Comparison (Test Set)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7708 | 0.7128 | 0.7053 | 0.709 | **0.8615** |
| Boosted Stumps (GBDT) | 0.8083 | 0.7526 | 0.7684 | 0.7604 | **0.8671** |
| Gaussian Naive Bayes | 0.7542 | 0.6452 | 0.8421 | 0.7306 | **0.8406** |
| KNN (k=11) | 0.8042 | 0.7449 | 0.7684 | 0.7565 | **0.8521** |

**Top Model by ROC-AUC:** **Boosted Stumps (GBDT)** (AUC = **0.8671**, Accuracy = **0.8083**)

### Logistic Regression Confusion Matrix
| | Predicted Died (0) | Predicted Survived (1) |
|---|---:|---:|
| **Actual Died (0)** | 118 (TN) | 27 (FP) |
| **Actual Survived (1)** | 28 (FN) | 67 (TP) |

## Top Predictive Features (Standardized Weights)
| Rank | Feature | Weight | Effect |
|---:|---|---:|---|
| 1 | `IsFemale` | +0.6297 | Increases survival odds |
| 2 | `IsPclass1` | +0.5077 | Increases survival odds |
| 3 | `Title_Miss` | +0.4799 | Increases survival odds |
| 4 | `LogFare` | +0.3131 | Increases survival odds |
| 5 | `Title_Mrs` | +0.2832 | Increases survival odds |
| 6 | `IsChild` | +0.2453 | Increases survival odds |
| 7 | `IsPclass2` | +0.2235 | Increases survival odds |
| 8 | `HasCabin` | +0.1926 | Increases survival odds |
| 9 | `IsAlone` | -0.1460 | Decreases survival odds |
| 10 | `Age` | -0.1124 | Decreases survival odds |

## K-Means Passenger Segments (k = 4)
| Segment | Count | Survival Rate | Avg Class | Avg Age | Avg Fare | Female % |
|---|---:|---:|---:|---:|---:|---:|
| Female Priority Group | 225 | 68.4% | 2.59 | 26.7 | £16.16 | 100.0% |
| First-Class Elite | 293 | 67.9% | 1.04 | 35.9 | £99.98 | 43.3% |
| Travelling Families | 241 | 26.1% | 2.78 | 14.8 | £20.71 | 14.9% |
| Solo Steerage Men | 441 | 10.4% | 2.7 | 29.0 | £15.13 | 0.0% |

## Limitations
- The bundled manifest is synthetic and modeled after the classic Kaggle Titanic dataset.
- Historical survival reflects emergency evacuation policies and class inequities; models are strictly educational.
