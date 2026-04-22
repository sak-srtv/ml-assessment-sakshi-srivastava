# B1. Problem Formulation 

## (a) 
* This problem can be formulated as a supervised machine learning regression task. The target variable is the number of items sold (items_sold) per store per month. Candidate input features include store attributes (store_id, store_size, location_type, competition_density), promotion type (promotion_type: one of flat_discount, bogo, free_gift, category_offer, loyalty_points), temporal features (month, year, day_of_week, is_month_end, is_weekend, is_festival), and potentially aggregated features like monthly footfall or previous month performance. 

* This is a regression problem because we are predicting a continuous numerical value (items sold) to maximize sales volume by selecting the optimal promotion for each store-month combination. 

* The justification for regression over classification is that we need to quantify the expected sales impact of each promotion to make comparative decisions, rather than just categorizing promotions as "good" or "bad". Based on the provided data, which contains daily transaction-level records with these features, the modelling would require aggregation to monthly store-level data.

## (b) 

* Using items sold (sales volume) as the target variable is more reliable than total sales revenue because revenue can be influenced by factors unrelated to promotion effectiveness, such as price changes, product mix variations, or external economic conditions. 

* Sales volume directly measures the quantity of items moved through promotions, providing a clearer indicator of customer response to marketing efforts. This illustrates the broader principle of selecting target variables that directly align with business objectives and are less susceptible to confounding factors. 

* In real-world ML projects, choosing targets that are proximal to the desired outcome (rather than distal metrics) improves model interpretability and decision-making reliability. The provided data directly includes items_sold as the target, supporting this choice.

## (c) 

* Instead of a single global model, I would implement separate models for different store location types (urban, semi-urban, rural) or even individual store-level models. This accounts for heterogeneous responses to promotions across locations, where urban stores might respond better to loyalty programs while rural stores prefer direct discounts. 

* A global model would average out these differences, leading to suboptimal recommendations. Store-specific models can capture unique local dynamics, competition, and customer behaviors that a single model cannot. The data shows variation in competition_density and location_type, justifying this stratified approach.

# B2. Data and EDA Strategy 

## (a) 

* The provided CSV data appears to be already joined at the transaction level, containing fields from all four tables: transaction_date (calendar), store_id with attributes (store_size, location_type, competition_density), promotion_type, and calendar flags (is_weekend, is_festival). For the final modelling dataset, I would aggregate this to monthly store-level grain (one row per store per month), with the target being the sum of items_sold for that month. Aggregations would include: total items_sold, average competition_density, count of weekend days, count of festival days, and the dominant promotion_type (assuming one primary promotion per month, as per the scenario). Additional features could include monthly footfall estimates or lagged sales from previous months.

## (b) 

1. **Distribution analysis of items_sold**: Plot histograms/boxplots by promotion_type and location_type to check for normality, outliers, and baseline differences. Findings of skewed distributions might necessitate log transformation; extreme outliers could indicate data quality issues requiring filtering. The data shows items_sold ranging from ~180-400, with potential variation by promotion.

2. **Correlation heatmap**: Examine relationships between numerical features (competition_density, month, day_of_week) and items_sold. Strong correlations with store attributes might suggest the need for store-specific models; weak promotion correlations could indicate insufficient data for certain promotions. The feature engineering notebook demonstrates extracting temporal features like month and day_of_week.

3. **Time series plots**: Plot items_sold over time by store and promotion_type to identify seasonality, trends, and promotion carryover effects. Seasonal patterns would inform month-specific features; lack of trends might suggest stationarity assumptions for time series models. The notebook performs temporal sorting and splitting, highlighting the importance of chronological order.

4. **Promotion effectiveness analysis**: Create bar charts or boxplots showing average items_sold by promotion_type, segmented by location_type and store_size. Differential responses across segments would justify stratified modelling; consistent patterns might allow for simpler global approaches. The data includes all five promotion types, allowing for comparative analysis.

## (c) 

* The imbalance (80% non-promotional transactions) could lead to a model that performs well on baseline sales but poorly predicts promotion effects, as it has limited exposure to promoted scenarios. To address this, I would either create a separate model for promotional periods only, or use sample weighting to give promoted transactions higher importance during training. Additionally, 

* I could augment the dataset by generating synthetic promoted scenarios based on observed patterns. Although the provided data only contains promoted transactions, this strategy would apply to imbalanced datasets.

# B3. Model Evaluation and Deployment 

## (a) 

* I would use a time-based train-test split: train on the first 24 months (2022-2023) and test on the final 12 months (2024). A random split is inappropriate because it would mix future and past data, allowing the model to learn from "future" information and overestimate performance on temporal patterns like seasonality. 

* For evaluation metrics, I would use Root Mean Squared Error (RMSE) to measure prediction accuracy of items_sold, and a custom "promotion selection accuracy" metric that measures how often the model correctly identifies the promotion that would yield the highest actual sales. RMSE provides a direct measure of prediction error magnitude, while selection accuracy assesses business value by counting correct optimization decisions. The feature engineering notebook demonstrates temporal splitting, reinforcing this approach.

## (b) 

* I would analyze feature importance scores (from tree-based models like Random Forest) or SHAP values to identify which features contribute most to predictions in each scenario. For December vs March recommendations, I would examine how seasonal features (month=12 vs month=3, is_festival flags) and calendar features differ, potentially showing that December's higher festival density drives loyalty program preference while March's lower promotional competition makes flat discounts more effective. 

* To communicate this, I would create a dashboard showing feature contributions for each recommendation, explaining that "December's higher festival frequency increases the value of loyalty points by X%, while March's lower promotional competition makes flat discounts Y% more effective." The data includes month and is_festival features, supporting this analysis.

## (c) 

* The model would be saved as a serialized object (e.g., pickle file or ONNX format) in a model registry. At the start of each month, new data would be collected, aggregated to store-month grain using the same feature engineering pipeline (including date features like month, day_of_week, is_month_end), and preprocessed. The model would generate predictions of items_sold for each of the five promotions per store, and the promotion with the highest predicted volume would be recommended. For monitoring, 

* I would track prediction accuracy metrics monthly, set up alerts for RMSE exceeding a threshold (e.g., 15% degradation), and implement A/B testing where some stores use model recommendations vs business-as-usual. Retraining would be triggered quarterly or when performance drops significantly, using the most recent 6 months as validation data. The preprocessing pipeline in the notebook (with categorical encoding and scaling) would be reused for consistency.
