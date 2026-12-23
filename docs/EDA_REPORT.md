# Titanic Passenger Survival Study — EDA Report

## 1. Executive Summary
- **Total Cleaned Passengers:** 1,200
- **Survived vs. Did Not Survive:** 462 Survived (**38.5%**) vs. 738 Did Not Survive (**61.5%**)
- **Gender Breakdown:** 32.3% Female • 67.7% Male
- **Average Age:** **27.4 yrs** (median **27.0**; survivors avg **27.8**, non-survivors **27.1**)
- **Average Fare:** **£37.16** (survivors avg **£56.0** vs. non-survivors **£25.37**)

## 2. Survival by Gender
| Gender | Total | Survived | Died | Survival Rate |
|---|---:|---:|---:|---:|
| Female | 388 | 298 | 90 | **76.8%** |
| Male | 812 | 164 | 648 | **20.2%** |

## 3. Survival by Passenger Class
| Class | Total | Survived | Died | Survival Rate |
|---|---:|---:|---:|---:|
| 1st Class | 292 | 203 | 89 | **69.5%** |
| 2nd Class | 268 | 113 | 155 | **42.2%** |
| 3rd Class | 640 | 146 | 494 | **22.8%** |

## 4. Survival by Age Group
| Age Group | Total | Survived | Survival Rate |
|---|---:|---:|---:|
| Child (0-11) | 83 | 54 | **65.1%** |
| Teen (12-17) | 230 | 73 | **31.7%** |
| Young Adult (18-29) | 408 | 133 | **32.6%** |
| Adult (30-54) | 447 | 185 | **41.4%** |
| Senior (55+) | 32 | 17 | **53.1%** |

## 5. Survival by Embarkation Port
| Port | Total | Survived | Survival Rate |
|---|---:|---:|---:|
| Cherbourg | 240 | 109 | **45.4%** |
| Queenstown | 101 | 32 | **31.7%** |
| Southampton | 859 | 321 | **37.4%** |

## 6. Survival by Family Size
| Family Category | Total | Survived | Survival Rate |
|---|---:|---:|---:|
| Solo | 460 | 156 | **33.9%** |
| Small (2-4) | 595 | 258 | **43.4%** |
| Large (5+) | 145 | 48 | **33.1%** |

## 7. Key Takeaways
1. **Gender was the strongest predictor:** women survived at a dramatically higher rate than men across every ticket class.
2. **Socioeconomic status mattered:** 1st Class passengers and those with higher fares or recorded cabins had much higher survival rates.
3. **"Women and children first":** Children (0–11) achieved far higher survival odds than adults and seniors.
4. **Optimal family size:** Small families (2–4) fared noticeably better than solo travelers and large families (5+).
5. **Embarkation port effect:** Passengers embarking at Cherbourg had a higher survival rate, largely driven by a higher share of 1st Class travelers.
