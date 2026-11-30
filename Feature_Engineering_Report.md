::cover
institution: BITS PILANI DIGITAL
course: Feature Engineering
label: Graded Assignment 1 Report
title: Feature Engineering Assignment
subtitle: Exploratory analysis, feature engineering and a reusable preprocessing pipeline for customer churn data
name: Darshan Bhupatbhai Joshi
id: 2026EM1100488
date: 30 November 2026
tools: Python (pandas, scikit-learn, matplotlib) for analysis and pipeline development
::end

# Executive Summary {unnumbered}

A subscription-based digital services provider requires a feature engineering pipeline that transforms raw customer data into a model-ready dataset for future churn prediction. The dataset contains 5,000 customer accounts and 32 variables, of which 47% of customers churned. Exploratory analysis identified a loading error that misclassified 3,212 valid "None" responses as missing, five redundant variables, nine right-skewed variables, values capped at fixed limits and two internally inconsistent variables.

The pipeline repairs structural gaps by rule, imputes the remaining gaps with training-set medians, applies a log transform to long-tailed variables, and encodes categorical variables ordinally or by one-hot encoding according to whether their order is meaningful. Five features were constructed from recognised churn drivers. A three-stage selection procedure (redundancy, relevance and multicollinearity) reduced 53 candidate inputs to 25 at a cross-validated ROC-AUC of 0.926, against 0.925 to 0.929 for the larger sets. Principal component analysis was evaluated and rejected because it reduced predictive information and interpretability. All steps are combined in a single scikit-learn pipeline that is fitted on training data only and handles missing values and unseen categories in new records.

::toc

::note The dataset is synthetic. All statistics are computed on the 4,000-record training partition unless otherwise stated. ROC-AUC values come from a baseline logistic regression model and serve only as a diagnostic of information retained, not as a performance estimate.

# Introduction and Approach {newpage}

## Business context and dataset

A subscription-based cloud communications and digital services organisation has observed rising customer attrition. Its retention team has consolidated customer data from several operational systems into a single table of 5,000 customer accounts and 32 variables, covering demographics, account and contract details, service usage, billing, customer service interactions and satisfaction measures. The target variable, `Churn`, indicates whether a customer was retained (0) or left the service (1). The data is synthetic but is designed to reproduce the characteristics of an enterprise customer analytics table, including missing values, skewed distributions, outliers, correlated variables and redundant variables.

## Objectives and structure of the report

The objective is to transform the raw table into a clean, model-ready feature set through a reusable pipeline, and to justify each preprocessing decision. {tab:structure} maps each part of the assignment to the question it addresses and the section in which it is answered.

::table tab:structure | Assignment parts mapped to the questions addressed and the corresponding sections
| Assignment part | Question addressed | Section |
|---|---|---|
| A. Understanding the dataset | What is the structure of the data, and which quality issues affect modelling? | 2 |
| B. Feature engineering strategy | How should missing values, skewness, outliers and categorical variables be treated? | 3 |
| C. Feature construction and selection | Which new features add information, and which variables should be retained? | 4 |
| D. Dimensionality reduction and pipeline | Is dimensionality reduction beneficial, and how are all steps combined? | 5 |
| E. Summary and reflection | What was decided, what was difficult, and what assumptions apply? | 6 |

Three principles guided the work. First, the data was split 80/20, stratified on `Churn` with `random_state = 42`, before any statistic was estimated, so that no information from the test records could leak into the fitted steps (Kaufman et al., 2012). Second, the simplest technique was used unless the data showed a clear need for a more complex one. Third, each major decision was supported by a statistic or a figure, and a baseline logistic regression with 5-fold cross-validation on the training set was used to confirm that preprocessing choices did not discard predictive information.

# Part A: Understanding the Dataset {newpage}

## Feature types and dataset summary

The dataset contains no duplicate records, and each `Customer_ID` is unique. Variables were classified by their meaning rather than by their storage type, since the classification determines how each variable is processed ({tab:types}).

::table tab:types | Classification of the 32 variables
| Type | Variables |
|---|---|
| Identifier | `Customer_ID` |
| Numeric, continuous (9) | Age, tenure (months and years), daily usage, monthly / annual / total charges, resolution time, engagement index |
| Numeric, counts (7) | Streaming services, monthly logins, inactivity days, late payments, support tickets, unresolved tickets, service disruptions |
| Ordinal scores (3) | Customer satisfaction (1 to 5), NPS (0 to 10), system stability (1 to 5) |
| Ordinal categorical (3) | `Contract_Type`, `Charge_Band`, `Tenure_Segment` |
| Nominal (7) and binary (1) | Gender, region, marital status, payment method, internet type, device protection, tech support tier; paperless billing |
| Target | `Churn`: 47.0% churned, 53.0% retained |

The classes are close to balanced, so resampling is unnecessary; stratified splitting preserves the ratio in both partitions. `Tech_Support_Tier` appears ordered (None < Standard < Premium) but is treated as nominal, because churn rises with the tier, a pattern that a monotonic ordinal code would misrepresent.

## Missing values

By default, `pandas.read_csv` interprets the string "None" as a missing value. In this dataset "None" is a valid response, indicating a customer with no internet plan or no technical support package. Under the default settings, `Tech_Support_Tier` appears 49% missing and `Internet_Service_Type` 15% missing; with `keep_default_na=False`, both variables are complete ({fig:missing}). The correction retains 3,212 valid observations and preserves two customer groups with distinct behaviour: customers without internet service churn at 33%, against an overall rate of 47%.

::figure fig:missing | Missing values under the default and corrected file reads | figures/fig02_missing_values.png | 78

After the correction, genuine missingness is limited to five variables: `Avg_Resolution_Time_Hours` (325, 6.5%), `Customer_Satisfaction_Score` (230), `Engagement_Index` (221), `Total_Charges` (164) and `Marital_Status` (97). In total, 81% of records are complete. Churn rates are similar for records with and without missing values (44% against 47% for satisfaction, for example), which is consistent with values missing at random (Little and Rubin, 2019). Two gaps follow rules present in the data:

* All customers with zero support tickets have a resolution time of exactly 0, so 36 of the missing resolution times can be set to 0 with certainty.
* `Total_Charges` lies within approximately 8% of `Monthly_Charges x Tenure_Months` (ratio 0.92 to 1.05), so a missing total can be reconstructed from the same record.

## Distributions, skewness and outliers

Nine variables have skewness above 1 ({fig:dist}). The most pronounced are resolution time (3.7) and daily usage (3.2), both with long right tails; daily usage has a median of 109 minutes and a maximum of 970. The extreme values appear plausible: there are no negative values, no usage above 24 hours per day and no case of unresolved tickets exceeding total tickets. All records were therefore retained.

::figure fig:dist | Distributions of the numeric and score variables, with skewness | figures/fig03_numeric_distributions.png | 100

Three further data quality issues were identified:

* **Values capped at fixed limits.** Observations accumulate at range boundaries: 174 customers aged exactly 18, 229 with a tenure of exactly 72 months and 45 with an engagement index of exactly 100. Adjacent values are rare, which indicates capping.
* **Inactivity beyond the defined window.** `Inactivity_Days` is defined over the previous month, yet 364 customers (7.3%) have values above 31.
* **Inconsistent service labels.** `Device_Protection = "No Internet"` should apply only to customers without internet service, but 639 Fiber or DSL customers carry this label.

The data does not indicate which value is correct in these cases. The values were left unchanged, no constructed feature depends on them, and they are recorded as limitations in Section 6.4.

## Redundant and correlated variables

Five variables duplicate information held in other variables ({tab:redundant}). Retaining two representations of the same quantity adds no predictive content, destabilises linear model coefficients and divides feature importance between the duplicates (Kuhn and Johnson, 2019). Moderate correlations elsewhere, such as streaming add-ons with monthly charges (r = 0.75) and engagement with daily usage (0.72), reflect related but distinct behaviours ({fig:corr}).

::table tab:redundant | Redundant variables and the evidence of duplication
| Variable | Duplicates | Evidence |
|---|---|---|
| `Tenure_Years` | `Tenure_Months / 12` | r = 1.00 |
| `Estimated_Annual_Charges` | `Monthly_Charges x 12` | r = 0.999 |
| `Total_Charges` | `Monthly_Charges x Tenure_Months` | r = 0.91 with tenure; ratio 0.92 to 1.05 |
| `Charge_Band` | Monthly charges binned at 50 and 95 | Non-overlapping bands |
| `Tenure_Segment` | Tenure binned at 12 and 36 months | Non-overlapping segments |

::figure fig:corr | Pearson correlation matrix of the numeric variables and churn | figures/fig05_correlation_heatmap.png | 82

## Relationships with churn

Tenure shows the strongest association with churn: the churn rate falls steadily from 70% in the first three months to 9% after four years. Contract type follows, at 57% for month-to-month, 42% for one-year and 26% for two-year contracts ({fig:category}). Higher monthly charges, longer inactivity, lower engagement and lower satisfaction are each associated with higher churn ({fig:numeric}).

::figure fig:category | Churn rate by category; the dashed line marks the overall rate of 47% | figures/fig06_churn_by_category.png | 100

Two results run against common expectations. Fiber customers (56%) and premium technical support customers (55%) churn at above-average rates, while NPS, gender, region, age and paperless billing show almost no association with churn. NPS is usually a strong predictor in practice, so its weak signal here is most likely an artefact of how the data was generated.

::figure fig:numeric | Numeric variables by churn status (outliers hidden for readability) | figures/fig07_numeric_vs_churn.png | 92

## Key observations

1. Valid "None" responses must be preserved; otherwise two complete variables appear substantially incomplete.
2. Genuine missingness is limited and consistent with randomness, so simple imputation is adequate, and two gaps can be filled exactly from rules in the data.
3. Five variables duplicate other variables and should be removed.
4. Nine variables are right-skewed with plausible long tails, which favours a transformation over outlier removal.
5. Tenure and contract type are the strongest churn drivers, followed by charges, inactivity, engagement and satisfaction; several variables, including NPS, show little or no association.
6. Capped values, inactivity above 31 days and inconsistent service labels reflect the synthetic origin of the data.

# Part B: Feature Engineering Strategy {newpage}

## Prevention of data leakage

Imputation medians, scaling parameters and category lists are all estimated from data. Estimating them on all 5,000 records would allow information from the test partition to enter the training process and would bias any later performance estimate upwards (Kaufman et al., 2012). The data was therefore split before any fitting, and every step that estimates a statistic is placed inside a scikit-learn pipeline (Pedregosa et al., 2011), so that it is fitted on training records only and refitted within each cross-validation fold.

## Treatment of missing values

Missing values fall into two categories. Structural gaps have a value determined by the logic of the data and are filled with that value; genuine gaps have no such rule and are filled with a statistic estimated on the training set ({tab:missing}).

::table tab:missing | Treatment of missing values and the justification for each choice
| Variable | Treatment | Justification |
|---|---|---|
| Internet type, tech support | "None" retained as a category | These are valid responses, not missing values. |
| Resolution time | 0 where no tickets were raised; otherwise the training median (10.7 h) | The zero follows from the data. The median is preferred because the mean (15 h) is inflated by a tail reaching 281 h. |
| Total charges | `Monthly_Charges x Tenure_Months` from the same record | A global median would assign a 2-month customer the charges of a 16-month customer. The variable is later removed as redundant but is repaired first. |
| Satisfaction score | Training median (3) | The mean (3.06) is not a valid score. KNN or iterative imputation would add complexity for 4.6% of records with no apparent pattern. |
| Engagement index | Training median | The distribution is close to symmetric, so the mean and median agree; the median keeps a single rule for all numeric variables. |
| Marital status | New category "Unknown" | Imputing the mode ("Married") would assert information that is not available. |

Missing-value indicator columns were considered and not adopted, because churn rates do not differ materially between records with and without missing values. The rule-based imputations use only values from the same record and therefore cannot transfer information between records.

## Numeric transformations

Three options were compared on the training set for the skewed variables: no transformation, `log1p` (the logarithm of 1 + x, which accommodates zeros) and the Yeo-Johnson power transform (Yeo and Johnson, 2000). `log1p` reduced skewness close to zero; daily usage, for example, moved from 3.3 to -0.4 ({fig:log}). Yeo-Johnson achieved marginally lower skewness, but it fits a separate parameter for each variable and is harder to interpret, so `log1p` was selected (Zheng and Casari, 2018). All numeric variables are then standardised to zero mean and unit variance, as required by PCA and by linear and distance-based models.

::figure fig:log | Distributions before (top) and after (bottom) the log1p transform, training set | figures/fig08_log_transform.png | 92

Tenure is an exception. It was log-transformed in the initial design because its skewness is 1.1, but the validation in Section 4.3 showed that this reduced ROC-AUC from 0.926 to 0.911. Churn declines approximately linearly with tenure, and tenure contains no extreme values (its maximum is 72), so a log transform distorts a relationship that is already linear. Tenure was therefore retained on its original scale; skewness alone is not treated as sufficient grounds for a transformation.

Outliers were neither clipped nor removed. The values are plausible, the log transform already limits their influence, and removing them would discard high-usage and slow-resolution cases that may be informative for churn.

## Encoding of categorical variables

Encodings were chosen according to whether a variable's order is genuine and consistent with the churn pattern ({tab:encoding}).

::table tab:encoding | Encoding of categorical and ordinal variables
| Variable(s) | Encoding | Justification |
|---|---|---|
| `Contract_Type` | Ordinal (0, 1, 2) | The ordering reflects commitment length, and churn declines monotonically across it. One column replaces three. |
| `Charge_Band`, `Tenure_Segment` | Ordinal | Ordered by definition; both are later removed as redundant. |
| Payment method, internet type, tech support and the remaining nominal variables | One-hot, unseen categories ignored | There is no natural order, or the order does not match the churn pattern. Each variable has at most five levels. |
| Paperless billing | Single binary column | Binary variable. |
| Satisfaction, NPS, system stability | Retained as numeric | Already ordered numeric scales. |

Target encoding was not used. Its advantage lies in high-cardinality variables, which are absent here, and it introduces a risk of target leakage unless it is cross-fitted (Micci-Barreca, 2001). Applying these steps to all variables produces a complete 4,000 x 48 training matrix, which Part C reduces.

# Part C: Feature Construction and Feature Selection {newpage}

## Constructed features

Five features were constructed, each reflecting a recognised driver of churn in subscription services ({tab:features}). All are computed row by row from variables present in the data and therefore introduce no leakage.

::table tab:features | Constructed features, their definitions and business rationale
| Feature | Definition | Rationale | Corr. with churn |
|---|---|---|---|
| `New_Flexible_Customer` | Month-to-month contract **and** tenure <= 12 months | Recent customers without a contract have no established habit and no exit cost | 0.33 |
| `Login_Inactivity_Ratio` | Logins / (inactivity days + 1) | Activity relative to idle time; low values suggest disengagement | -0.19 |
| `Unresolved_Ticket_Ratio` | Unresolved / total tickets (0 if none) | Share of reported problems still open | 0.09 |
| `Pain_Point_Count` | Late payments + unresolved tickets + service disruptions | Combined measure of billing, support and service friction | 0.12 |
| `Total_Services` | Streaming add-ons + device protection + tech support + internet | Number of products held | 0.21 |

::figure fig:engineered | Churn rate across the constructed features, training set; the dashed line marks the average | figures/fig09_engineered_features.png | 100

`New_Flexible_Customer` shows the largest effect: 76% of these customers churn, compared with 38% of all others ({fig:engineered}). It captures an interaction that neither tenure nor contract type expresses on its own. `Total_Services` is positively associated with churn, the reverse of the usual assumption that more products increase loyalty; in this data a larger product holding corresponds to a higher bill. Three further candidates were evaluated and rejected for lack of signal: price per service (r = -0.03), billing consistency, defined as `Total / (Monthly x Tenure)` (r = 0.00), and usage per login (r = -0.10, weaker than daily usage alone at -0.14).

## Feature selection methodology

Feature selection was carried out in three stages, all on the training set.

**Stage 1: redundancy.** `Customer_ID` and the five redundant variables identified in Section 2.4 were removed.

**Stage 2: relevance.** Each remaining variable was assessed with two measures: simple association, using absolute correlation with churn for numeric variables and Cramer's V (Cramer, 1946) for categorical variables with a threshold of 0.05, and mutual information (Kraskov et al., 2004), which also captures non-linear relationships but is noisy at small values, with a threshold of 0.005 ({fig:signal}). A variable was removed only if it fell below both thresholds, so that a single noisy estimate cannot cause its removal. Seven variables were removed: `Support_Tickets_Count`, `Marital_Status`, `Gender`, `Region`, `Device_Protection`, `Paperless_Billing` and `Age`. All five constructed features were retained. Removing the personal attributes also prevents a model trained on this feature set from differentiating customers on them.

::figure fig:signal | Relevance of each variable under both measures; grey bars mark variables removed in Stage 2 | figures/fig10_feature_signal.png | 92

**Stage 3: multicollinearity.** Because the constructed features are derived from existing variables, overlap between them was expected. Multicollinearity was assessed on the scaled training data with two rules: for each pair with |r| > 0.8, the variable with the weaker association with churn was removed; then, while any variance inflation factor (VIF) exceeded 10 (O'Brien, 2007), the variable with the weakest association with churn among those with VIF above 5 was removed. One-hot columns were excluded, since the columns of each group sum to one by construction. {tab:vif} lists the removals.

::table tab:vif | Variables removed in the multicollinearity stage
| Overlap identified | r / VIF | Removed |
|---|---|---|
| `Inactivity_Days` and `Login_Inactivity_Ratio` | r = -0.95 | `Login_Inactivity_Ratio` |
| `Num_Streaming_Services` and `Total_Services` | r = 0.85 | `Num_Streaming_Services` |
| `Unresolved_Tickets_Count` and `Unresolved_Ticket_Ratio` | r = 0.83 | `Unresolved_Ticket_Ratio` |
| `Monthly_Charges` and `Total_Services` | r = 0.83 | `Total_Services` |
| `Pain_Point_Count` and its three components | VIF = 20.4 | `Service_Disruption_Events` |

Three of the five constructed features were removed at this stage. Monthly logins vary little (standard deviation of approximately 4), so `Login_Inactivity_Ratio` is effectively an inverse of inactivity days. The two retained features, `New_Flexible_Customer` and `Pain_Point_Count`, contain information not available from any single original variable. After this stage the maximum VIF fell from 48 to 5.3.

## Validation of the selection

The effect of each selection stage was measured with 5-fold cross-validated logistic regression on the training set, with the full pipeline refitted within each fold ({tab:cv}).

::table tab:cv | Cross-validated ROC-AUC for successive feature sets (training set, 5 folds)
| Feature set | Model inputs | CV ROC-AUC |
|---|---|---|
| A. All original variables | 48 | 0.925 |
| B. A + 5 constructed features | 53 | 0.928 |
| C. B without low-relevance variables | 35 | 0.929 |
| D. B without redundant and low-relevance variables | 30 | 0.929 |
| **E. Final set (D without collinear variables)** | **25** | **0.926** |
| F. Final set with log-transformed tenure (initial design) | 25 | 0.911 |

Removing redundant and low-relevance variables has no measurable cost. The multicollinearity stage reduces ROC-AUC by 0.003, about one third of the standard deviation across folds (0.009), which is within sampling variation. In return, the model receives 25 inputs instead of 53, and no variable is a near-duplicate of another. Row F shows the effect of the initial log transform of tenure; the loss became visible only after `Tenure_Years` was removed, because the raw and transformed tenure variables had compensated for each other while both were present.

## Final feature set

The final feature set contains 18 variables, which produce 25 model inputs after one-hot encoding. Five long-tailed variables are log-transformed and scaled (daily usage, inactivity days, late payments, unresolved tickets and resolution time); nine are scaled on their original scale (tenure, monthly logins, monthly charges, satisfaction, NPS, system stability, engagement, `New_Flexible_Customer` and `Pain_Point_Count`); contract type is encoded ordinally; and payment method, internet type and tech support tier are one-hot encoded. The full specification is given in Appendix B.

# Part D: Dimensionality Reduction and Pipeline Design {newpage}

## Assessment of dimensionality reduction

Principal component analysis (Jolliffe and Cadima, 2016) was applied to the final 25-column training matrix to assess whether dimensionality reduction would be beneficial ({fig:pcavar}).

::figure fig:pcavar | Explained variance by principal component, final feature matrix | figures/fig11_pca_variance.png | 82

* **Variance is widely dispersed.** The first component explains 11% of the variance, and 15 of 25 components are required to reach 90%. With redundant and collinear variables already removed, little shared variance remains to compress.
* **Predictive information is lost.** With 15 components, cross-validated ROC-AUC falls from 0.926 to 0.918; with 5 components it falls to 0.865. PCA retains the directions of greatest variance without reference to the target.
* **Interpretability is reduced.** A retention team can act on "a new customer on a month-to-month contract", but not on a high score for an abstract component.

PCA was therefore not included in the final pipeline. With 25 inputs and 4,000 training records, dimensionality is not a constraint. If future versions of the data add a large number of usage variables, PCA can be inserted as an additional pipeline step.

## Interpretation of the principal components

The loadings remain useful as a consistency check ({fig:loadings}). The first component represents activity (engagement, usage and logins against inactivity), the second represents service friction (pain points, unresolved tickets and late payments), and the third represents early-life risk (`New_Flexible_Customer` against tenure and contract length). These correspond to the themes used in feature construction. However, each component combines variables that a business would need to examine separately, and monthly charges, one of the strongest churn drivers, does not feature among the leading loadings of any of the three.

::figure fig:loadings | Top eight loadings of the first three principal components | figures/fig12_pca_loadings.png | 100

## Pipeline architecture

The preprocessing is implemented as a scikit-learn `Pipeline` with two stages ({fig:pipeline}).

::figure fig:pipeline | Architecture of the final preprocessing pipeline | figures/fig13_pipeline_architecture.png | 100

1. **`ChurnFeatureBuilder`**, a custom transformer, applies the two rule-based repairs, constructs the five features and removes the redundant, low-relevance and collinear variables. It performs row-level operations only and learns no parameters, so it behaves identically on training and new data. Features are constructed before variables are removed, because one removed variable (service disruptions) is a component of `Pain_Point_Count`.
2. **`ColumnTransformer`**, fitted on the training set only, applies median imputation, `log1p` and standard scaling to skewed numeric variables; median imputation and standard scaling to the other numeric variables; most-frequent imputation, ordinal encoding and scaling to ordinal variables; and imputation with "Unknown" followed by one-hot encoding, with unseen categories ignored, to nominal variables.

## Verification of the pipeline

The pipeline was verified against leakage, consistency and imperfect input. The imputer's stored medians match the training-set medians rather than the full-data medians; training and test outputs share the same 25 columns with no missing values; and synthetic new records containing an unseen region, missing fields and reordered columns were transformed without error. The complete set of checks is listed in Appendix A.

# Part E: Summary and Reflection {newpage}

## Summary of decisions

Valid "None" responses were preserved, and the data was split before any fitting. Missing values were imputed by deterministic rules where the data supports them and by training-set medians otherwise. Long-tailed variables were log-transformed, with tenure kept on its original scale, and all numeric variables were standardised. Contract type was encoded ordinally and the remaining categorical variables were one-hot encoded. Five features were constructed and two were retained after the multicollinearity check. In total, 6 redundant, 7 low-relevance and 5 collinear variables were removed, and PCA was not applied. The final representation has 25 non-collinear inputs and a cross-validated ROC-AUC of 0.926, against 0.925 to 0.929 for the larger feature sets.

## Challenges

* **Misclassification of "None".** The default `read_csv` behaviour treated valid responses as missing, which made two complete variables appear substantially incomplete.
* **Hidden structure in the missing values.** The deterministic rules behind two missing-value patterns became apparent only when the affected variables were examined together with related variables.
* **Inconsistent and capped variables.** Inactivity above 31 days, conflicting "No Internet" labels and accumulations at age 18 and tenure 72 could not be resolved, because the data is synthetic and the correct values cannot be established.
* **Overlap between constructed and original features.** Three constructed features were individually informative but largely duplicated existing variables; the overlap was detected only by testing features against each other rather than against the target alone.
* **Skewness as a basis for transformation.** The initial log transform of tenure reduced cross-validated performance. The relationship between a variable and the target, not its distribution alone, should guide the choice of transformation.

## Benefits of the pipeline

The pipeline is a single object that is fitted once and can then be applied to any new batch of customer records. All fitted operations sit inside it, which prevents leakage and ensures that cross-validation refits every step within each fold (Hastie et al., 2009). It handles missing values, unseen categories and reordered columns, and individual decisions, such as the choice of scaler, the addition of PCA or the attachment of a model, can be changed by editing a single step.

## Assumptions and limitations

* **Timing of measurement.** All variables are assumed to have been recorded before the churn event. Any variable recorded afterwards would leak the outcome; this cannot be verified from the data.
* **Missingness mechanism.** Missing values are assumed to be missing at random, based on comparable churn rates between records with and without gaps. With 97 to 325 missing values per variable this is reasonable but not proven.
* **Unresolved data quality issues.** Capped values, inactivity above 31 days and the inconsistent "No Internet" labels were retained unchanged.
* **Analyst thresholds.** The selection thresholds (0.05, 0.005, |r| > 0.8 and VIF > 10) are stated explicitly but remain judgements.
* **Selection outside cross-validation.** The selection rules were determined once on the training set and then fixed, so the validation that reuses that set is slightly optimistic. Performing selection inside each fold would remove this bias at the cost of a more complex pipeline.
* **Encoding for linear models.** Complete one-hot groups are retained. This suits regularised and tree-based models; an unregularised linear model would require one column per group to be dropped.
* **Diagnostic model only.** The ROC-AUC values come from a single baseline model and do not estimate final model performance.
* **Synthetic data.** Some patterns, such as the 47% churn rate and the absence of an NPS effect, may not generalise to real customer populations.

# References {unnumbered}

::ref Cramer, H. (1946). *Mathematical methods of statistics*. Princeton University Press.
::ref Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The elements of statistical learning: Data mining, inference, and prediction* (2nd ed.). Springer.
::ref Jolliffe, I. T., & Cadima, J. (2016). Principal component analysis: A review and recent developments. *Philosophical Transactions of the Royal Society A, 374*(2065), 20150202.
::ref Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), 1-21.
::ref Kraskov, A., Stogbauer, H., & Grassberger, P. (2004). Estimating mutual information. *Physical Review E, 69*(6), 066138.
::ref Kuhn, M., & Johnson, K. (2019). *Feature engineering and selection: A practical approach for predictive models*. CRC Press.
::ref Little, R. J. A., & Rubin, D. B. (2019). *Statistical analysis with missing data* (3rd ed.). Wiley.
::ref Micci-Barreca, D. (2001). A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems. *ACM SIGKDD Explorations Newsletter, 3*(1), 27-32.
::ref O'Brien, R. M. (2007). A caution regarding rules of thumb for variance inflation factors. *Quality & Quantity, 41*(5), 673-690.
::ref Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.
::ref Yeo, I.-K., & Johnson, R. A. (2000). A new family of power transformations to improve normality or symmetry. *Biometrika, 87*(4), 954-959.
::ref Zheng, A., & Casari, A. (2018). *Feature engineering for machine learning: Principles and techniques for data scientists*. O'Reilly Media.

# Appendix A: Pipeline Verification Checks {appendix newpage}

The following checks were run on the fitted pipeline. All checks passed.

::table tab:checks | Verification checks on the fitted preprocessing pipeline
| Check | Result | Detail |
|---|---|---|
| Stratified split preserves the class ratio | PASS | Churn rate 47.0% in training and test partitions |
| Imputer fitted on training data only | PASS | Stored median for daily usage 110.6 equals the training median (full data: 109.3) |
| Constructed feature definitions valid | PASS | Unresolved ratio within [0, 1]; login ratio positive; no missing values |
| Training and test outputs aligned | PASS | 25 columns in the same order in both partitions |
| No missing values after transformation | PASS | 0 in training (4,000 x 25) and test (1,000 x 25) outputs |
| Unseen category in a new record | PASS | Region "North-East" encoded without error |
| Missing fields in a new record | PASS | Engagement, satisfaction, marital status and total charges missing; output complete |
| Zero tickets with missing resolution time | PASS | Resolution time set to 0 by rule |
| Reordered input columns | PASS | Output columns unchanged |
| Serialisation and reloading | PASS | Reloaded pipeline reproduces identical output |
| Reproducibility across library versions | PASS | Identical results with pandas 2.2 / scikit-learn 1.6 and later versions |

# Appendix B: Final Feature Specification {appendix}

::table tab:spec | Variables in the final feature set and their processing
| Variable | Origin | Processing | Model inputs |
|---|---|---|---|
| `Avg_Daily_Usage_Minutes` | Original | Median imputation, log1p, scaling | 1 |
| `Inactivity_Days` | Original | Median imputation, log1p, scaling | 1 |
| `Late_Payments_Count` | Original | Median imputation, log1p, scaling | 1 |
| `Unresolved_Tickets_Count` | Original | Median imputation, log1p, scaling | 1 |
| `Avg_Resolution_Time_Hours` | Original | Zero rule, median imputation, log1p, scaling | 1 |
| `Tenure_Months` | Original | Median imputation, scaling | 1 |
| `Monthly_Logins` | Original | Median imputation, scaling | 1 |
| `Monthly_Charges` | Original | Median imputation, scaling | 1 |
| `Customer_Satisfaction_Score` | Original | Median imputation, scaling | 1 |
| `NPS_Score` | Original | Median imputation, scaling | 1 |
| `System_Stability_Score` | Original | Median imputation, scaling | 1 |
| `Engagement_Index` | Original | Median imputation, scaling | 1 |
| `New_Flexible_Customer` | Constructed | Median imputation, scaling | 1 |
| `Pain_Point_Count` | Constructed | Median imputation, scaling | 1 |
| `Contract_Type` | Original | Mode imputation, ordinal encoding, scaling | 1 |
| `Payment_Method` | Original | "Unknown" imputation, one-hot encoding | 4 |
| `Internet_Service_Type` | Original | "Unknown" imputation, one-hot encoding | 3 |
| `Tech_Support_Tier` | Original | "Unknown" imputation, one-hot encoding | 3 |
| **Total** | | | **25** |
