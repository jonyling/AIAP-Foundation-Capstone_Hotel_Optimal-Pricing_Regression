# jonyling-Capstone

## 'Optimal_Price' Prediction - ML model to predict the optimal price of rooms for a hotel in Tokyo

A machine learning project to predict predict the optimal price of rooms for a hotel in Tokyo, using data provided by AIAP-Foundation, preprocess the data, engineer more features, and create pipelines using at least 3 methods or models. Built with Python, this project leverages libraries like Pandas, Scikit-learn, and YAML for configuration.

## Comprehensive_Literature_Review

### 1. Introduction

Hotel room price prediction is a critical application of machine learning (ML) in the hospitality industry, enabling dynamic pricing strategies to maximize revenue through Average Daily Rate (ADR) optimization and demand forecasting, which in this case is not required; 'Stock_Levels' would preferably be sold out. This review synthesizes findings from recent studies and industry reports on best practices, methodologies, model architectures, feature engineering techniques, and evaluation metrics specifically for tabular regression problems. Tabular data in this context, as shared by AIAP-Foundation, includes structured features like historical prices, seasonality, historical price and competitor rates, from a dataset that has been synthetically produced. The focus of the literature review is on the regression task predicting 'Optimal_Price', drawing from sources in academic papers, industry blogs, and practical implementations.

### 2. Best Practices

Best practices emphasize data quality, integration, and iterative model refinement to handle the volatile nature of hospitality demand. What is following are recommended best practices, not exactly what is happening for this project:

- Data Collection and Quality Assurance: Use 1–4 years of historical data from property management systems (PMS), online travel agencies (OTAs) like Booking.com, and competitors to ensure robustness. Clean data by handling missing values (e.g., median imputation for agent IDs) and removing outliers (e.g., ADR >5000). Comply with privacy regulations like GDPR for guest data.
- Hybrid Approaches: Combine ML with domain expertise for handling unforeseen events (e.g., pandemics) and retrain models quarterly or during peak seasons to adapt to market changes.
- Scalability and Integration: Implement MLOps pipelines (e.g., ZenML) for automated data ingestion, training, and deployment, integrating with PMS for real-time pricing.
- Ethical Considerations: Focus on interpretable models to avoid biases in pricing that could disadvantage certain customer segments.
- Continuous model calibration with recent data and reevaluation of features aligns hotel pricing with fast-changing market dynamics.
- For more advanced models, traditional regression metrics (MAE, RMSE) are necessary but insufficient. Business-centered measures such as expected revenue gain, RevPAR (Revenue per Available Room) uplift, and quantile loss for pricing uncertainty etc. are necessary, but not within the scope of this project.
- Most academically tractable and industry-adopted pipelines separate demand modeling and optimization: first predict demand as a function of price (or elasticity), then optimize price using those estimates and business constraints (minimum price, inventory goals, channel commission). However, this is not within the scope of this project.
| Best Practice | Rationale | Source Example |
|--------------|--------------|--------------|
| Historical Data Span (1–4 years) | Captures seasonality and trends | AltexSoft (<https://www.altexsoft.com/blog/hotel-price-prediction/>) |
| Quarterly Retraining | Adapts to volatility | Techspian (<https://www.techspian.com/blog/hotel-revenue-management/hotel-price-prediction-adr-forecasting-smarter-moves-higher-revenue/>) |
| Data Privacy Compliance | Protects sensitive info | Analytics Vidhya (<https://www.analyticsvidhya.com/blog/2023/10/demand-based-hotel-room-pricing/>) |

### 3. Methodologies

Methodologies frame price prediction as a supervised regression problem; however, for this project, time-series elements have not been incorporated by the AIAP-Foundation dataset.

- Problem Formulation: Treat as tabular regression for ADR prediction, using historical reservations and external signals (e.g., events). For dynamic pricing, extend to pickup forecasting (predicting unsold rooms).
- Pipeline Workflow: Ingest data → Preprocess (cleaning, encoding) → Feature engineering → Train/evaluate models → Deploy with monitoring. Use 80/20 train-test splits and cross-validation to prevent overfitting.
- Advanced Techniques: Incorporate methods like RandomForest for baseline comparisons or PCA for dimensionality reduction in booking curves. Systematic reviews highlight AI-based solutions like deep learning for non-linear patterns in hotel data. Neural networks can capture nonlinearities and complex feature interactions in dynamic pricing environments.
- Advanced regression techniques such as geographically weighted regression help identify spatial heterogeneity and unique local drivers for hotel price variation, especially where location, environment, and amenities vary.
- Hospitality-Specific: Leverage revenue management systems for real-time competitor scraping and event calendars to inform predictions.
Key methodologies include end-to-end MLOps for scalability and hybrid statistical-ML approaches for interpretability.

### 4. Model Architectures

Ensemble and tree-based models dominate due to their handling of tabular data's mixed types and non-linearities, outperforming simple linear models in complex hospitality scenarios.

| Model Architecture | Description | Strengths in Hospitality | Performance Example |
|-------------------|-------------------|-------------------|-------------------|
| Linear Regression | Baseline for linear trends in ADR. | Simple, interpretable; quick for initial prototyping. | RMSE ~20–30 on Kaggle datasets |
| Random Forest | Ensemble of decision trees with bagging. | Handles categorical features well; robust to outliers like demand spikes. | "R²=0.894, MSE=14.485 (best in demand pricing) |
| XGBoost/LightGBM | Gradient boosting with regularization. | High accuracy on large tabular data; fast training for daily updates. | Superior for competitor analysis; RMSE~10 in ADR forecasting |
| LSTM/RNN | Deep learning for sequential data. | Captures temporal dependencies in bookings and prices. | Effective for time-series ADR; used in GCC hotel studies |
| ARIMA | Statistical time-series baseline. | Good for weekly ADR trends without ML complexity. | RMSE=10 for average ADR=160 |
| PCA + Pickup Models | Dimensionality reduction + regression. | Interpretable for occupancy-linked pricing. | Outperforms clustering in European hotels |

Recommendations: Start with Linear Regression as baseline, and then Random Forest, XGBoost, LightGBM for tabular data; PCA + Pickup models to reduce dimensions if feasible. ARIMA / LSTM / RNN are more for sequential / time-series data which is not the case here. Note: It might be worth considering to combine gradient-boosted methods with neural nets or linear models for incremental improvements.

### 5. Feature Engineering Techniques

Feature engineering transforms raw tabular data (e.g., seasons, stock levels) into predictive signals, crucial for capturing hospitality nuances like seasonality.

- Handling Categorical Data: Label encoding or one-hot for variables like Season, Product_Category, Special_Events. Dummy variables for Transportation_Route_Options.
- Derived Features: Create aggregates like price differentials (Optimal_Price - Average_Competitor_Price) and Sales_Volume x Historical_Price for Total Revenue.
- External Features: Extract day-of-week, lead time, distance_to_city (from "Distance_to_City_Centre"), event flags from Special_Events.
- Dimensionality Reduction: PCA on booking curves to group patterns, reducing features from high-dimensional tables.
- Outlier Handling: Remove extreme prices (e.g., <50 or >5000) and Customer_Rating (>5) etc.
- Calculate metrics such as Spearman etc. to test for any correlations or trends between features.
- Distinguish missingness (e.g., absent competitor price) as a separate informative feature; use robust imputation for numeric fields and consistent category tokens for categoricals.
| Technique | Application in Dataset | Benefit |
|--------------|--------------|--------------|
| Label Encoding | "Season, Stock_Levels" | Converts strings to numerics for tree models |
| Derived Aggregates | Sales_Volume + Stock_Levels → Demand Proxy | Captures inventory pressure |
| PCA Reduction | Multi-feature booking patterns | Improves interpretability in tabular regression |
| External Augmentation | Special_Events + Competitor_Price | Accounts for demand surges |
- Note: For model training and validation, cross-validation is necessary.

### 6. Evaluation Metrics

Metrics assess prediction accuracy, with emphasis on error minimization for revenue-sensitive tasks.

- Primary Metrics: RMSE and MSE for absolute/quadratic errors in price forecasts; R² for explained variance.
- Percentage-Based: MAPE for relative errors, useful in varying price ranges (e.g., budget vs. luxury).
- Cross-Validation: 5-fold CV for robustness; track with MLflow.
- Explainable AI (XAI) methods like SHAP and LIME are powerful in elucidating feature impacts and addressing stakeholder transparency concerns.

| Metric | Formula Insight | Use Case,Example Value |
|--------------|--------------|--------------|
| RMSE,√(MSE); penalizes large errors | Overall price accuracy | 10 (ADR=160) |
| R² | 1 - (SS_res / SS_tot)Model fit | 0.894 (Random Forest) |
| MAPE | ((1/n) Σ((actual - pred)/actual)) × 100 | 5.5% |

Select RMSE for primary evaluation in regression, R2 and MAPE for supplementary metrics.

## 7. Interpretability & model explainability

- **Global feature importance:** GBDT gain/SHAP summary plots to identify the most influential features.
- **Local explanations:** SHAP force plots or LIME for example-specific rationales to RM users.
- **Partial dependence plots** and **ICE plots** to visualize marginal effects (e.g., how price or lead time affects predicted demand).
- **Counterfactual explainers** to show minimal changes to features that would change recommended price.

Interpretability is crucial for revenue managers to trust and adopt models. Provide dashboards that link explanations to business KPIs.

---

## 8. Operationalization & deployment considerations

- **Latency & throughput:** Price serving often needs low latency (sub-second) for OTAs; lightweight models or precomputed tables can help.
- **Data pipelines:** Build robust ETL for external signals (competitor prices, events) and ensure reproducibility with feature stores and versioning.
- **Safeguards:** Business rules (min/max price, brand parity) and human-in-the-loop approvals for aggressive prices.
- **A/B testing & offline simulation:** Test pricing policies in controlled experiments or simulators before full rollout.

---

## 9. Ethical, legal & business constraints

- Avoid discriminatory pricing practices. Ensure prices do not systematically disadvantage protected groups.
- Comply with local price parity regulations (some jurisdictions restrict differential pricing across channels).
- Transparent customer communication and clear refund/cancellation policies reduce reputational risk.

---

## 10. Recommended pipeline for the capstone

1. **Exploratory Data Analysis (EDA):** temporal patterns, missingness, and basic correlations.
2. **Feature engineering:** build seasonal, competitor-relative, and target-encoded categorical features.
3. **Baseline models:** linear regression and a LightGBM regressor predicting either historical RM price or revenue-maximizing price proxy.
4. **Advanced modeling:** Do RandomForest and XGBooster, and then add quantile LightGBM, try CatBoost for categorical handling, optionally test TabNet/TabTransformer if dataset size permits.
5. **Validation:** Do Cross-Validation.
6. **Evaluation:** report MAE/RMSE plus simulated RevPAR uplift; produce SHAP explainability reports.
7. **Ablation studies:** demonstrate which feature groups contribute most to performance.

---

## 11. Common pitfalls and how to avoid them

- **Temporal leakage:** avoid using features that would not be known at prediction time (e.g., future occupancy).
- **Mistaking observed price for optimal price:** modeling historical prices without accounting for demand-at-price creates bias. Prefer demand modeling or expert-labeled optimal prices when possible.
- **Overfitting to hotel-specific quirks:** use grouped validation and regularization, and prefer models that generalize across properties.

---

## 12. Suggested further reading (examples to search)

- Surveys on deep learning for tabular data and comparisons of GBDTs vs deep models.
- Papers on dynamic hotel pricing, RL in revenue management, and elasticity-aware demand models.
- Industry case studies on revenue-management systems and OTA pricing strategies.

---

## Appendix A — Practical checklist for implementation

- [ ] Confirm target variable (price vs demand vs optimal price)
- [ ] Build calendar/enrichment pipeline (holidays, events, competitor scrape)
- [ ] Implement time-aware CV and grouped holdouts
- [ ] Train LightGBM baseline and tune with Optuna
- [ ] Produce SHAP explainability report and a small dashboard
- [ ] Simulate revenue impact before any live experiment

---

## Appendix B — Example model hyperparameter ranges (starting point)

- **LightGBM:** num_leaves 31–127, learning_rate 0.01–0.2, n_estimators 500–2000 (use early stopping), min_data_in_leaf 20–100
- **CatBoost:** iterations 500–2000, learning_rate 0.01–0.2, depth 4–10
- **Quantile regression (LightGBM):** set objective to quantile with alpha values for desired quantiles (e.g., 0.1, 0.5, 0.9)

---

### Closing note

This document is intended as an actionable, project-oriented literature synthesis tailored to tabular regression for hotel room pricing. If you want, I can now:

- Extract specific guidance and hyperparameter suggestions tuned to your uploaded dataset (run feature importance and baseline models),
- Produce code notebooks for the recommended pipeline (EDA, feature engineering, LightGBM baseline, CV, SHAP), or
- Create visual slides summarizing this review for your Capstone presentation.

Tell me which follow-up you prefer and I will proceed.
