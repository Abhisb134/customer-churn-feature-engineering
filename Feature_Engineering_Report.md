# Feature Engineering Assignment

**Graded Assignment 1: Customer Churn Feature Engineering**

## Introduction to the Dataset

The dataset describes 5,000 customer accounts of a subscription-based cloud communications and digital services provider. Each record contains 32 variables covering customer demographics, account and contract details, service usage, billing, customer service interactions and satisfaction measures. The target variable, `Churn`, indicates whether a customer was retained (0) or left the service (1); 47% of the customers in the dataset churned. The data is synthetic but designed to resemble an enterprise customer analytics table, including missing values, skewed distributions, outliers, correlated variables and redundant variables.

The objective of this report is to prepare the data for future churn modelling through a reusable feature engineering pipeline, and to justify each preprocessing decision. Predictive performance is not the objective; a baseline logistic regression model is used only as a diagnostic, to confirm that the feature engineering choices do not discard useful information.

## Part A: Understanding the Dataset

### A.1 Feature types and dataset summary

The dataset contains no duplicate records, and each `Customer_ID` is unique. Variables were classified by their meaning rather than by their storage type, since the classification determines how each variable is treated later.

| Type | Variables |
|---|---|
| Identifier | `Customer_ID` |
| Numeric, continuous (9) | Age, tenure (months and years), daily usage, monthly / annual / total charges, resolution time, engagement index |
| Numeric, counts (7) | Streaming services, monthly logins, inactivity days, late payments, support tickets, unresolved tickets, service disruptions |
| Ordinal scores (3) | Customer satisfaction (1 to 5), NPS (0 to 10), system stability (1 to 5) |
| Ordinal categorical (3) | `Contract_Type`, `Charge_Band`, `Tenure_Segment` |
| Nominal (7) and binary (1) | Gender, region, marital status, payment method, internet type, device protection, tech support tier; paperless billing |
| Target | `Churn`: 47.0% churned, 53.0% retained |

The classes are close to balanced, so resampling is unnecessary. `Tech_Support_Tier` appears ordered (None < Standard < Premium) but is treated as nominal, because churn rises with the tier, a pattern that a monotonic ordinal code would misrepresent.

### A.2 Missing values

By default, `pandas.read_csv` interprets the string `"None"` as a missing value. In this dataset `"None"` is a valid response, indicating a customer with no internet plan or no technical support package. Under the default settings, `Tech_Support_Tier` appears 49% missing and `Internet_Service_Type` 15% missing. With `keep_default_na=False`, both variables are complete. The correction retains 3,212 valid observations and preserves two customer groups with distinct behaviour; customers without internet service, for example, churn at 33% against an overall rate of 47%.

![Missing values under the default and corrected CSV reads](figures/fig02_missing_values.png)

After the correction, genuine missingness is limited to five variables: `Avg_Resolution_Time_Hours` (325, 6.5%), `Customer_Satisfaction_Score` (230), `Engagement_Index` (221), `Total_Charges` (164) and `Marital_Status` (97). In total, 81% of records are complete. Churn rates are similar for records with and without missing values (44% against 47% for satisfaction, for example), which is consistent with values missing at random.

Two of these gaps follow rules present in the data itself:

* All customers with zero support tickets have a resolution time of exactly 0, so 36 of the missing resolution times can be set to 0 with certainty.
* `Total_Charges` lies within approximately 8% of `Monthly_Charges x Tenure_Months` (ratio 0.92 to 1.05), so a missing total can be reconstructed from the same record.

### A.3 Distributions, skewness and outliers

Nine variables have skewness above 1. The most pronounced are resolution time (3.7) and daily usage (3.2), both with long right tails; daily usage has a median of 109 minutes and a maximum of 970. The extreme values appear plausible: there are no negative values, no usage above 24 hours per day, and no case of unresolved tickets exceeding total tickets. All records were therefore retained.

![Distributions of all numeric variables](figures/fig03_numeric_distributions.png)

Three further data quality issues were identified:

* **Values clipped at fixed limits.** Observations accumulate at range boundaries: 174 customers aged exactly 18, 229 with a tenure of exactly 72 months, and 45 with an engagement index of exactly 100. Adjacent values are rare, which indicates capping.
* **Inactivity beyond the defined window.** `Inactivity_Days` is defined over the previous month, yet 364 customers (7.3%) have values above 31.
* **Inconsistent service labels.** `Device_Protection = "No Internet"` should apply only to customers without internet service, but 639 Fiber or DSL customers carry this label. The two variables appear to have been generated independently.

The data does not indicate which value is correct in these cases. The values were left unchanged, no engineered feature depends on them, and they are recorded as limitations in Part E.

### A.4 Redundant and correlated variables

| Variable | Duplicates | Evidence |
|---|---|---|
| `Tenure_Years` | `Tenure_Months / 12` | r = 1.00 |
| `Estimated_Annual_Charges` | `Monthly_Charges x 12` | r = 0.999 |
| `Total_Charges` | `Monthly_Charges x Tenure_Months` | r = 0.91 with tenure; ratio 0.92 to 1.05 |
| `Charge_Band` | Monthly charges binned at 50 and 95 | Non-overlapping bands |
| `Tenure_Segment` | Tenure binned at 12 and 36 months | Non-overlapping segments |

Retaining two representations of the same information adds no predictive content, destabilises linear model coefficients and divides feature importance between the duplicates. Moderate correlations elsewhere, such as streaming add-ons with monthly charges (r = 0.75) and engagement with daily usage (0.72), reflect related but distinct behaviours.

![Correlation matrix](figures/fig05_correlation_heatmap.png)

### A.5 Relationships with churn

![Churn rate by category](figures/fig06_churn_by_category.png)

Tenure shows the strongest association with churn. The churn rate falls steadily from 70% in the first three months to 9% after four years. Contract type follows: 57% for month-to-month, 42% for one-year and 26% for two-year contracts. Higher monthly charges, longer inactivity, lower engagement and lower satisfaction are each associated with higher churn.

Two results run against common expectations. Fiber customers (56%) and premium technical support customers (55%) churn at above-average rates. NPS, gender, region, age and paperless billing show almost no association with churn. NPS is usually a strong predictor in practice, so its weak signal here is most likely an artefact of how the data was generated.

![Numeric variables by churn status](figures/fig07_numeric_vs_churn.png)

### A.6 Key observations

1. Valid "None" responses must be preserved; otherwise two complete variables appear substantially incomplete.
2. Genuine missingness is limited and consistent with randomness, so simple imputation is adequate, and two gaps can be filled exactly from rules in the data.
3. Five variables duplicate other variables and should be removed.
4. Nine variables are right-skewed with plausible long tails, which favours a log transform over outlier removal.
5. Tenure and contract type are the strongest churn drivers, followed by charges, inactivity, engagement and satisfaction; several variables, including NPS, show little or no association.
6. Capped values, inactivity above 31 days and inconsistent service labels reflect the synthetic origin of the data.

## Part B: Designing a Feature Engineering Strategy

### B.1 Train/test split and prevention of leakage

Imputation medians, scaling parameters and category lists are all estimated from data. Estimating them on all 5,000 records would allow information from the test records to enter the training process. The data was therefore split 80/20, stratified on `Churn` with `random_state = 42`, before any imputer, scaler or encoder was fitted. All learned statistics come from the 4,000 training records, and all fitted steps sit inside a scikit-learn pipeline.

### B.2 Missing values

Missing values fall into two categories. **Structural** gaps have a value determined by the logic of the data and are filled with that value. **Genuine** gaps have no such rule and are filled with a statistic estimated on the training set.

| Variable | Treatment | Justification |
|---|---|---|
| Internet type, tech support | "None" retained as a category | These are valid responses, not missing values. |
| Resolution time | 0 where no tickets were raised; otherwise the training median (10.7 h) | The zero follows from the data. The median is preferred because the mean (15 h) is inflated by a tail reaching 281 h. |
| Total charges | `Monthly_Charges x Tenure_Months` from the same record | A global median would assign a 2-month customer the charges of a 16-month customer. The variable is later removed as redundant but is repaired first for completeness. |
| Satisfaction score | Training median (3) | The mean (3.06) is not a valid score. KNN or iterative imputation would add complexity for 4.6% of records with no apparent pattern. |
| Engagement index | Training median | The distribution is close to symmetric, so the mean and median agree; the median keeps a single rule for all numeric variables. |
| Marital status | New category "Unknown" | Imputing the mode ("Married") would assert information that is not available. |

Missing-value indicator columns were considered and not adopted, since churn rates do not differ materially between records with and without missing values. The two rule-based imputations use only values from the same record and therefore cannot transfer information between records.

### B.3 Numeric transformations

Three options were compared on the training set for the skewed variables: no transformation, `log1p` (the logarithm of 1 + x) and the Yeo-Johnson power transform. `log1p` reduced skewness close to zero; daily usage, for example, moved from 3.3 to -0.4. Yeo-Johnson achieved marginally lower skewness, but it fits a separate parameter for each variable and is harder to interpret, so `log1p` was selected. All numeric variables are then standardised to zero mean and unit variance, as required by PCA and by linear or distance-based models.

![Distributions before and after log1p](figures/fig08_log_transform.png)

Tenure is an exception. It was log-transformed in the initial design because its skewness is 1.1, but the validation in C.3 showed that this reduced ROC-AUC from 0.926 to 0.911. Churn declines approximately linearly with tenure, and tenure contains no extreme values (its maximum is 72), so a log transform distorts a relationship that is already linear. Tenure was therefore retained on its original scale; skewness alone is not treated as sufficient grounds for a transformation.

Outliers were neither clipped nor removed. The values are plausible, the log transform already limits their influence, and removing them would discard high-usage and slow-resolution cases that may be informative for churn.

### B.4 Encoding of categorical variables

| Variable(s) | Encoding | Justification |
|---|---|---|
| `Contract_Type` | Ordinal (0, 1, 2) | The ordering reflects commitment length, and churn declines monotonically across it. One column replaces three. |
| `Charge_Band`, `Tenure_Segment` | Ordinal | Ordered by definition. Both are later removed as redundant. |
| Payment method, internet type, tech support and the remaining nominal variables | One-hot, with unseen categories ignored | There is no natural order, or the order does not match the churn pattern. Each variable has at most five levels. |
| Paperless billing | Single binary column | Binary variable. |
| Satisfaction, NPS, system stability | Retained as numeric | Already ordered numeric scales. |

Target encoding was not used. Its advantage lies in high-cardinality variables, which are absent here, and it introduces a risk of target leakage unless it is cross-fitted. Applying these steps to all variables produces a complete 4,000 x 48 training matrix, which Part C reduces.

## Part C: Feature Construction and Feature Selection

### C.1 Constructed features

Five features were constructed, each reflecting a recognised driver of churn in subscription services. All are computed row by row and therefore introduce no leakage.

| Feature | Definition | Rationale | Corr. with churn |
|---|---|---|---|
| `New_Flexible_Customer` | Month-to-month contract **and** tenure <= 12 months | Recent customers without a contract have no established habit and no exit cost | 0.33 |
| `Login_Inactivity_Ratio` | Logins / (inactivity days + 1) | Activity relative to idle time; low values suggest disengagement | -0.19 |
| `Unresolved_Ticket_Ratio` | Unresolved / total tickets (0 if none) | Share of reported problems still open | 0.09 |
| `Pain_Point_Count` | Late payments + unresolved tickets + service disruptions | Combined measure of billing, support and service friction | 0.12 |
| `Total_Services` | Streaming add-ons + device protection + tech support + internet | Number of products held | 0.21 |

![Churn rate across the constructed features](figures/fig09_engineered_features.png)

`New_Flexible_Customer` shows the largest effect: 76% of these customers churn, compared with 38% of all others. It captures an interaction that neither tenure nor contract type expresses on its own. `Total_Services` is positively associated with churn, the reverse of the usual assumption that more products increase loyalty; in this data a larger product holding corresponds to a higher bill.

Three further candidates were evaluated and rejected: price per service (r = -0.03), billing consistency, defined as `Total / (Monthly x Tenure)` (r = 0.00), and usage per login (r = -0.10, weaker than daily usage alone at -0.14).

### C.2 Feature selection

Feature selection was carried out in three stages, all on the training set.

**Stage 1: redundancy.** `Customer_ID` and the five redundant variables identified in A.4 were removed.

**Stage 2: relevance.** Each remaining variable was assessed with two measures: simple association (absolute correlation with churn for numeric variables, Cramer's V for categorical variables, threshold 0.05) and mutual information (MI), which also captures non-linear relationships but is noisy at small values (threshold 0.005). A variable was removed only if it fell below both thresholds. Seven variables were removed: `Support_Tickets_Count`, `Marital_Status`, `Gender`, `Region`, `Device_Protection`, `Paperless_Billing` and `Age`. All five constructed features were retained. `NPS_Score`, `System_Stability_Score`, `Service_Disruption_Events` and `Avg_Resolution_Time_Hours` fall below the association threshold but exceed the MI threshold, and were retained as a conservative choice. Removing the personal attributes also prevents a model trained on this feature set from differentiating customers on them.

![Feature relevance under both measures](figures/fig10_feature_signal.png)

**Stage 3: multicollinearity.** Because the constructed features are derived from existing variables, overlap between them was expected. Multicollinearity was assessed on the scaled training data using two rules. First, for each pair with |r| > 0.8, the variable with the weaker association with churn was removed. Second, while any variance inflation factor (VIF) exceeded 10, the variable with the weakest association with churn among those with VIF above 5 was removed. One-hot columns were excluded, since the columns of each group sum to one by construction.

| Overlap identified | r / VIF | Removed |
|---|---|---|
| `Inactivity_Days` and `Login_Inactivity_Ratio` | r = -0.95 | `Login_Inactivity_Ratio` |
| `Num_Streaming_Services` and `Total_Services` | r = 0.85 | `Num_Streaming_Services` |
| `Unresolved_Tickets_Count` and `Unresolved_Ticket_Ratio` | r = 0.83 | `Unresolved_Ticket_Ratio` |
| `Monthly_Charges` and `Total_Services` | r = 0.83 | `Total_Services` |
| `Pain_Point_Count` and its three components | VIF = 20.4 | `Service_Disruption_Events` |

Three of the five constructed features were removed at this stage. Monthly logins vary little (standard deviation of approximately 4), so `Login_Inactivity_Ratio` is effectively an inverse of inactivity days. The two retained features, `New_Flexible_Customer` and `Pain_Point_Count`, contain information not available from any single original variable. After this stage the maximum VIF fell from 48 to 5.3.

### C.3 Validation of the selection

The effect of each selection stage was measured with 5-fold cross-validated logistic regression on the training set only, with the full pipeline refitted within each fold.

| Feature set | Model inputs | CV ROC-AUC |
|---|---|---|
| A. All original variables | 48 | 0.925 |
| B. A + 5 constructed features | 53 | 0.928 |
| C. B without low-relevance variables | 35 | 0.929 |
| D. B without redundant and low-relevance variables | 30 | 0.929 |
| **E. Final set (D without collinear variables)** | **25** | **0.926** |
| F. Final set with log-transformed tenure (initial design) | 25 | 0.911 |

Removing redundant and low-relevance variables has no measurable cost. The multicollinearity stage reduces ROC-AUC by 0.003, about one third of the standard deviation across folds (0.009), which is within sampling variation. In return, the model receives 25 inputs instead of 53 and no variable is a near-duplicate of another. Row F shows the effect of the initial log transform of tenure; the loss became visible only after `Tenure_Years` was removed, because the raw and transformed tenure variables had compensated for each other while both were present.

### C.4 Final feature set

The final feature set contains 18 variables, giving 25 model inputs after one-hot encoding:

* Log-transformed and scaled (5): daily usage, inactivity days, late payments, unresolved tickets, resolution time
* Scaled (9): tenure, monthly logins, monthly charges, satisfaction, NPS, system stability, engagement, `New_Flexible_Customer`, `Pain_Point_Count`
* Ordinal (1): contract type
* One-hot (3): payment method, internet type, tech support tier

## Part D: Dimensionality Reduction and Pipeline Design

### D.1 Assessment of dimensionality reduction

Principal component analysis (PCA) was applied to the final 25-column training matrix to assess whether dimensionality reduction would be beneficial.

![Explained variance](figures/fig11_pca_variance.png)

* **Variance is widely dispersed.** The first component explains 11% of the variance, and 15 of 25 components are required to reach 90%. With redundant and collinear variables already removed, little shared variance remains to compress.
* **Predictive information is lost.** With 15 components, cross-validated ROC-AUC falls from 0.926 to 0.918; with 5 components it falls to 0.865. PCA retains the directions of greatest variance without reference to the target.
* **Interpretability is reduced.** A retention team can act on "a new customer on a month-to-month contract", but not on a high score for an abstract component.

PCA was therefore not included in the final pipeline. With 25 inputs and 4,000 training records, dimensionality is not a constraint. If future versions of the data add a large number of usage variables, PCA can be inserted as an additional pipeline step.

### D.2 Interpretation of the principal components

![Loadings of the first three components](figures/fig12_pca_loadings.png)

The loadings remain useful as a consistency check. The first component represents activity (engagement, usage and logins against inactivity), the second represents service friction (pain points, unresolved tickets and late payments), and the third represents early-life risk (`New_Flexible_Customer` against tenure and contract length). These correspond to the themes used in feature construction. However, each component combines variables that a business would need to examine separately, and monthly charges, one of the strongest churn drivers, does not feature among the leading loadings of any of the three.

### D.3 Pipeline architecture

![Pipeline architecture](figures/fig13_pipeline_architecture.png)

The preprocessing is implemented as a scikit-learn `Pipeline` with two stages.

1. **`ChurnFeatureBuilder`**, a custom transformer, applies the two rule-based repairs, constructs the five features and removes the redundant, low-relevance and collinear variables. It performs row-level operations only and learns no parameters, so it behaves identically on training and new data. Features are constructed before variables are removed, because one removed variable (service disruptions) is a component of `Pain_Point_Count`.
2. **`ColumnTransformer`**, fitted on the training set only, applies:
    * Skewed numeric variables: median imputation, `log1p`, standard scaling
    * Other numeric variables: median imputation, standard scaling
    * Ordinal variables: most-frequent imputation, ordinal encoding, standard scaling
    * Nominal variables: imputation with "Unknown", one-hot encoding with unseen categories ignored

### D.4 Verification of the pipeline

* The medians stored by the imputer match the training-set medians rather than the full-data medians (daily usage: 110.6 against 109.3), confirming that no test data was used in fitting.
* Training and test outputs contain the same 25 columns in the same order, with no missing values.
* Three synthetic new records, with an unseen region, several missing fields, zero tickets with a missing resolution time and a shuffled column order, were transformed without error and without missing output values.
* The fitted pipeline can be serialised with `joblib` and reproduces identical output after reloading.

## Part E: Summary and Reflection

### E.1 Summary of decisions

Valid "None" responses were preserved, and the data was split before any fitting. Missing values were imputed by deterministic rules where the data supports them and by training-set medians otherwise. Long-tailed variables were log-transformed, with tenure kept on its original scale, and all numeric variables were standardised. Contract type was encoded ordinally and the remaining categorical variables were one-hot encoded. Five features were constructed and two were retained after the multicollinearity check. In total, 6 redundant, 7 low-relevance and 5 collinear variables were removed, and PCA was not applied. The final representation has 25 non-collinear inputs and a cross-validated ROC-AUC of 0.926, against 0.925 to 0.929 for the larger feature sets.

### E.2 Challenges

* The default `read_csv` behaviour misclassified valid "None" responses as missing, which made two complete variables appear substantially incomplete.
* The deterministic structure behind two of the missing-value patterns became apparent only when the affected variables were examined together with related variables.
* Several variables are internally inconsistent or capped (inactivity above 31 days, conflicting "No Internet" labels, accumulations at age 18 and tenure 72). Because the data is synthetic, the correct values cannot be established.
* Three constructed features were individually informative but largely duplicated existing variables. The overlap was detected only by testing features against each other rather than against the target alone.
* The initial log transform of tenure, chosen on the basis of skewness, reduced cross-validated performance. The relationship between a variable and the target, not its distribution alone, should guide the choice of transformation.

### E.3 Benefits of the pipeline

The pipeline is a single object that is fitted once and can then be applied to any new batch of customer records. All fitted operations sit inside it, which prevents leakage and ensures that cross-validation refits every step within each fold. It handles missing values, unseen categories and reordered columns. Individual decisions, such as the choice of scaler, the addition of PCA or the attachment of a model, can be changed by editing a single step.

### E.4 Assumptions and limitations

* All variables are assumed to have been recorded before the churn event. Any variable recorded afterwards would leak the outcome; this cannot be verified from the data.
* Missing values are assumed to be missing at random, based on comparable churn rates between records with and without gaps. With 97 to 325 missing values per variable this is reasonable but not proven.
* Capped values, inactivity above 31 days and the inconsistent "No Internet" labels were retained unchanged.
* The thresholds (0.05, 0.005, |r| > 0.8 and VIF > 10) are analyst choices. They are stated explicitly but remain judgements.
* The selection rules were determined once on the whole training set and then fixed, so the cross-validation check that reuses that set is slightly optimistic. Performing selection inside each fold would remove this bias at the cost of a more complex pipeline.
* Complete one-hot groups are retained, with no reference category dropped. This suits regularised and tree-based models; an unregularised linear model would require one column per group to be dropped.
* The ROC-AUC values are produced by a single baseline model and serve only as a diagnostic, not as a performance estimate.
* As the data is synthetic, some patterns, such as the 47% churn rate and the absence of an NPS effect, may not generalise to real customer populations.
