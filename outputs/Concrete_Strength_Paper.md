# Predictive Modeling of Concrete Compressive Strength Using Machine Learning, Deep Artificial Neural Networks, and Hybrid Blending Ensemble

## Abstract

Machine learning models often predict concrete compressive strength with very small reported errors. Many of these results come from random splits of a public dataset in which the same mixture appears at several ages, so a model can be tested on mixtures it has already seen. This study compares nine single models, including a shallow and a deep artificial neural network (ANN), with a hybrid blending ensemble that combines tree ensembles, support vector regression and the deep ANN. The dataset contains 1,005 unique records from 428 mixtures. Every model was tuned and tested in 15 folds under two protocols: record-wise cross-validation, and mixture-grouped cross-validation in which all ages of a mixture stay together. Hybrid blending reached a root mean square error (RMSE) of 3.92 MPa and R² of 0.941 with record-wise folds, but 4.82 MPa and 0.909 for new mixtures, an increase in error of 22.9%. The best single model also changed, from gradient boosting to extra trees. For new mixtures, blending had a lower mean RMSE than every single model, but its advantage over the tree ensembles and the deep ANN was not statistically significant, and a simple average performed equally well. Including the deep ANN lowered the blending RMSE by only 0.09 MPa, which was not significant. Errors were largest at 60 MPa and above, where strength was underestimated by 4.96 MPa on average. The results show that the validation protocol affected the reported accuracy more than the choice between the leading models, and that mixture-grouped validation should be used when a model is intended for new mixtures.

## Keywords

concrete compressive strength; machine learning; deep artificial neural network; blending ensemble; grouped cross-validation; data leakage

## Introduction

Compressive strength is the property most often used to specify and accept concrete. It is normally measured by crushing specimens after 28 days, which makes mixture development slow and costly. Strength depends on the amounts of cement, supplementary cementitious materials, water, admixture and aggregates, and on age, and these effects interact in a nonlinear way. This has made strength prediction one of the most active uses of machine learning in concrete research (Li et al., 2022).

Early work showed that artificial neural networks could learn the relation between mixture composition and strength (Kasperkiewicz et al., 1995; Yeh, 1998b). The dataset compiled by Yeh later became public (Yeh, 1998a) and is now a common benchmark. Recent studies on it report high accuracy with boosting methods (Abioye et al., 2025; Elshaarawy et al., 2024), deep neural networks (Naved et al., 2024) and stacked ensembles (Ansary, 2026a; Dewangan et al., 2026).

These results are difficult to interpret for one reason. The dataset records many mixtures at several ages. If records are divided at random, the same mixture can be in both the training and the test data. The model is then partly tested on its ability to interpolate the strength development of a known mixture, not on its ability to predict a new one. Recent work on the same dataset has shown that this makes the reported error too small for random forest, XGBoost and stacking models (Alshamrani, 2026). It is not yet clear how the effect changes the comparison between deep neural networks, tree ensembles and hybrid ensembles that combine them.

This study addresses that question. Its contributions are:

- a comparison of nine single models, including a shallow and a deep ANN, under record-wise and mixture-grouped cross-validation with identical tuning;

- a hybrid blending ensemble of tree ensembles, support vector regression and a deep ANN, with weights learned only from held-out training data;

- an ablation that measures what the deep ANN and the learned weights add to the ensemble;

- an analysis of where the remaining errors for new mixtures occur.

## Background

### Base learners

Random forests average many decision trees trained on resampled data (Breiman, 2001). Extra trees add randomness to the choice of split points, which reduces variance further (Geurts et al., 2006). Gradient boosting builds trees one after another, each correcting the errors of the previous ones (Friedman, 2001), and XGBoost is a regularised and efficient implementation of this idea (Chen & Guestrin, 2016). Support vector regression fits a smooth function in a kernel space and ignores errors below a set tolerance (Smola & Schölkopf, 2004). A feed-forward ANN learns layers of nonlinear transformations. In this paper, an ANN with one hidden layer is called shallow, and one with three or more is called deep.

### Combining models

Different learners make partly different errors, so a combination can be more accurate than its members. In stacked generalisation, a second model learns how to combine predictions that the base models made for data they were not trained on (Wolpert, 1992). Restricting the combination weights to non-negative values makes the result more stable (Breiman, 1996). Blending is a simpler form: the base models are trained on one part of the training data, and the weights are learned from the remaining part.

### Data leakage

Leakage occurs when information that would not be available in real use reaches the training process, and it makes performance look better than it is (Kapoor & Narayanan, 2023; Sasse et al., 2025). One form arises when related observations are divided between training and test data. In concrete datasets, records of the same mixture at different ages are related in this way.

## Literature Review

### Neural networks

An early study trained a fuzzy-ARTMAP network on about 340 high-performance concrete mixtures and found a significant correlation between measured and predicted strength (Kasperkiewicz et al., 1995). Yeh modelled high-performance concrete with neural networks (Yeh, 1998b) and later used such models inside a mixture optimisation method (Yeh, 1999). In more recent comparisons, a neural network was more accurate than a decision tree and a random forest (Chopra et al., 2018), and more accurate than linear regression, a support vector machine and a regression tree (Sah & Hong, 2024). Results are not uniform, however: another comparison favoured a fuzzy logic method (Cihan, 2019).

Deeper networks have been studied for foamed concrete (Nguyen et al., 2019) and ternary-blended concrete (Choi et al., 2023). On 1,030 records, a tuned network with five hidden layers reached an R² of 0.89 (Naved et al., 2024). A study of forty-five network configurations found that the optimisation algorithm and the size of the network interact (Ziolkowski, 2025). Depth alone therefore does not guarantee better predictions.

### Tree ensembles

Tree ensembles often lead comparisons on tabular concrete data. Adaptive boosting has been proposed for strength prediction (Feng et al., 2020). On 1,030 records, CatBoost reached an R² of 0.966 and an RMSE of 3.06 MPa (Elshaarawy et al., 2024), and XGBoost and gradient boosting were the best of eight algorithms (Abioye et al., 2025). For quaternary-blend concrete, CatBoost again had the lowest error of four boosting methods (Mustapha et al., 2024). Studies that explain such models usually name age, cement content or both among the most influential inputs (Abioye et al., 2025; Elshaarawy et al., 2024; Mustapha et al., 2024), and the learned relations generally agree with known concrete behaviour (Ekanayake et al., 2022).

### Hybrid and stacked ensembles

Several studies combine base learners through a second model. Examples include four tree ensembles combined with linear regression (Li & Wang, 2025), three boosting methods combined with an elastic net, with an RMSE of 4.071 MPa (Ansary, 2026a), and boosting models constrained to follow physical trends (Ansary, 2026b). One study included a shallow neural network next to random forest and XGBoost (Dewangan et al., 2026).

### Validation

A smaller and more recent group of studies asks whether reported accuracy reflects real use. For the dataset used here, XGBoost had a mean RMSE of 5.78 MPa when mixtures were kept together and 3.94 MPa when records were split at random, and stacking was not clearly better than XGBoost (Alshamrani, 2026). A public replication package examines the same problem for six models and for prediction intervals (Ukhalkar, 2026). For fly ash concrete, 27.5% of test records in random splits had a near-duplicate in the training data (Thang & Nguyen, 2026). Larger losses appear when whole source studies (Ullah & Qamar, 2026) or binder systems (Mardani et al., 2026) are held out.

## Research Gap

Three points remain open in the studies reviewed above.

First, grouped validation of this dataset has concentrated on tree ensembles, linear models and their combinations (Alshamrani, 2026). Deep ANNs are usually compared with tree ensembles without stating that mixtures were kept together. It is therefore uncertain whether their relative standing holds for new mixtures.

Second, hybrid ensembles are generally reported as a whole. We did not find a study that measured, under mixture-grouped validation, how much a deep ANN contributes to a blending ensemble or whether learned weights are better than a simple average.

Third, an average error does not show where a model fails. Errors by strength level matter in practice, because an overestimated or underestimated strength has different consequences for safety and cost.

## Research Objectives

1. Compare single machine learning models and shallow and deep ANNs for predicting concrete compressive strength under two validation protocols.

2. Develop a hybrid blending ensemble that combines tree ensembles, support vector regression and a deep ANN.

3. Measure how much record-wise validation underestimates the error for new mixtures.

4. Determine what the deep ANN and the learned weights add to the ensemble.

5. Identify the inputs and strength ranges that govern the remaining errors.

## Research Questions

1. How much does the prediction error increase when all records of a mixture are kept in the same fold?

2. Is hybrid blending more accurate than the best single models for new mixtures?

3. Does a deep ANN improve a blending ensemble that already contains strong tree models?

## Hypotheses

1. Record-wise cross-validation gives a lower error than mixture-grouped cross-validation.

2. Hybrid blending has a lower error than each of its base models for new mixtures.

3. Removing the deep ANN from the ensemble increases its error.

## Research Methodology

### Data

The study uses the public Concrete Compressive Strength dataset (Yeh, 1998a), which was introduced with an early neural network study (Yeh, 1998b). It contains 1,030 laboratory records with eight inputs: cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate (all in kg/m³) and age in days. The output is compressive strength in MPa. There are no missing values. We removed 25 exact duplicates, which left 1,005 records.

A mixture was defined as a unique combination of the seven ingredient amounts. The records belong to 428 mixtures. Of these, 182 mixtures occur more than once and account for 759 records (75.5%).

### Input variables

Two variables were derived from the original inputs and given to every model. The water–binder ratio is

$$
w_b = \frac{W}{C + S + F}
$$

where $W$, $C$, $S$ and $F$ are the amounts of water, cement, slag and fly ash. The natural logarithm of age represents the slowing gain in strength over time.

### Single models

Nine models were compared: ridge regression, k-nearest neighbours, support vector regression, random forest, extra trees, gradient boosting, XGBoost, a shallow ANN and a deep ANN. The ANNs used rectified linear units and the Adam optimiser (Kingma & Ba, 2014). Inputs and output were standardised for ridge regression, k-nearest neighbours, support vector regression and the ANNs, using training data only.

### Hybrid blending ensemble

The ensemble combines six base models: support vector regression, random forest, extra trees, gradient boosting, XGBoost and the deep ANN. In each outer fold, the training data were divided again. The base models were trained on 80% of them and predicted the other 20%. The weights were found by non-negative least squares:

$$
\min_{w_m \geq 0} \sum_{i \in B} \left( y_i - \sum_{m=1}^{6} w_m p_{im} \right)^2
$$

where $B$ is the blending part, $y_i$ is the measured strength and $p_{im}$ is the prediction of model $m$. The weights were scaled to a sum of one. The base models were then trained again on all training data of the fold, and their test predictions were combined with these weights.

Four alternatives were tested: blending without the deep ANN, blending with the four tree ensembles only, a simple average of the six base models, and stacking, in which the weights were learned from the out-of-fold predictions of the inner cross-validation.

### Validation protocols

Both protocols used five-fold cross-validation repeated three times with different random divisions, giving 15 test folds. In the record-wise protocol, records were assigned to folds at random. In the mixture-grouped protocol, all records of a mixture were assigned to the same fold. Hyperparameters were selected in each outer training set by an inner three-fold cross-validation. The inner folds and the blending split followed the same protocol as the outer folds, so no test information was used for tuning or weighting.

### Evaluation

Accuracy was measured with the coefficient of determination (R²), RMSE, mean absolute error (MAE) and mean absolute percentage error (MAPE). Differences in RMSE between hybrid blending and the other models were tested with the corrected resampled t-test, which accounts for the overlap between training sets (Nadeau & Bengio, 2003):

$$
t = \frac{m_d}{\sqrt{\left( \frac{1}{k} + \frac{n_2}{n_1} \right) s_d^2}}
$$

where $m_d$ and $s_d^2$ are the mean and variance of the differences over $k = 15$ folds, and $n_1$ and $n_2$ are the numbers of training and test records. The p values were adjusted with the Holm method separately for each protocol, and 0.05 was used as the significance level.

The influence of each input was measured by shuffling its values in the grouped test folds and recording the increase in the RMSE of hybrid blending. The derived variables were recalculated after each shuffle.

## Experimental Setup

The experiments were run in Python with scikit-learn (Pedregosa et al., 2012) and XGBoost (Chen & Guestrin, 2016). All random processes used fixed seeds. The hyperparameter values below were searched completely in every outer training set.

| Model | Values searched | Fixed settings |
|---|---|---|
| Ridge regression | Penalty 0.1, 1, 10 | – |
| k-nearest neighbours | Neighbours 3, 5, 9 | Distance weights |
| Support vector regression | C 3, 10, 30; gamma 0.05, 0.1, 0.2 | Radial kernel, epsilon 0.05 |
| Random forest | Share of inputs per split 0.4, 0.7; minimum leaf size 1, 3 | 300 trees |
| Extra trees | Share of inputs per split 0.6, 1.0; minimum leaf size 1, 3 | 300 trees |
| Gradient boosting | Depth 3, 5; trees 400, 800 | Learning rate 0.05, row sample 0.8, input sample 0.6 |
| XGBoost | Depth 3, 5; trees 400, 800 | Learning rate 0.05, row and column sample 0.8, L2 penalty 2 |
| Shallow ANN | L2 penalty 0.01, 1.0 | One hidden layer of 64 neurons |
| Deep ANN | Hidden layers 128-64-32 or 64-64-32-16; L2 penalty 0.1, 1.0 | As for the shallow ANN |

Both ANNs were trained for 300 epochs with a learning rate of 0.002 and a batch size of 64. Under the grouped protocol, the network with three hidden layers was selected in 12 of 15 folds.

## Results

### Data characteristics

The dataset covers a wide range of mixtures and ages. Strength varies from 2.33 to 82.60 MPa, with a mean of 35.25 MPa.

**Table 1. Descriptive statistics of the 1,005 unique records**

| Variable | Unit | Mean | SD | Minimum | Median | Maximum |
|---|---|---|---|---|---|---|
| Cement | kg/m³ | 278.63 | 104.35 | 102.00 | 265.00 | 540.00 |
| Slag | kg/m³ | 72.04 | 86.17 | 0.00 | 20.00 | 359.40 |
| Fly ash | kg/m³ | 55.54 | 64.21 | 0.00 | 0.00 | 200.10 |
| Water | kg/m³ | 182.07 | 21.34 | 121.75 | 185.70 | 247.00 |
| Superplasticizer | kg/m³ | 6.03 | 5.92 | 0.00 | 6.10 | 32.20 |
| Coarse aggregate | kg/m³ | 974.38 | 77.58 | 801.00 | 968.00 | 1145.00 |
| Fine aggregate | kg/m³ | 772.69 | 80.34 | 594.00 | 780.00 | 992.60 |
| Age | days | 45.86 | 63.73 | 1.00 | 28.00 | 365.00 |
| Compressive strength | MPa | 35.25 | 16.28 | 2.33 | 33.80 | 82.60 |

### Record-wise cross-validation

With record-wise folds, gradient boosting and XGBoost were the most accurate single models, with mean RMSE values of 3.94 and 3.97 MPa. The deep ANN (4.40 MPa) was more accurate than the shallow ANN (4.67 MPa). Hybrid blending reached 3.92 MPa and stacking 3.84 MPa, so the combinations offered almost no gain over the best single model.

**Table 2. Test performance with record-wise cross-validation (mean ± SD of 15 folds)**

| Model | R² | RMSE (MPa) | MAE (MPa) | MAPE (%) |
|---|---|---|---|---|
| Ridge regression | 0.815 ± 0.012 | 6.98 ± 0.43 | 5.46 ± 0.29 | 19.8 ± 1.8 |
| k-nearest neighbours | 0.887 ± 0.019 | 5.44 ± 0.49 | 3.65 ± 0.26 | 12.6 ± 1.3 |
| Support vector regression | 0.908 ± 0.015 | 4.92 ± 0.50 | 3.33 ± 0.23 | 11.0 ± 0.9 |
| Random forest | 0.917 ± 0.013 | 4.66 ± 0.48 | 3.26 ± 0.20 | 11.6 ± 1.0 |
| Extra trees | 0.920 ± 0.016 | 4.59 ± 0.54 | 2.94 ± 0.21 | 10.0 ± 0.9 |
| Gradient boosting | 0.940 ± 0.013 | 3.94 ± 0.51 | 2.61 ± 0.20 | 9.1 ± 0.7 |
| XGBoost | 0.940 ± 0.010 | 3.97 ± 0.44 | 2.68 ± 0.21 | 9.2 ± 0.8 |
| Shallow ANN | 0.917 ± 0.013 | 4.67 ± 0.45 | 3.32 ± 0.20 | 11.4 ± 1.0 |
| Deep ANN | 0.926 ± 0.016 | 4.40 ± 0.51 | 3.05 ± 0.25 | 10.2 ± 1.2 |
| Simple average | 0.940 ± 0.012 | 3.98 ± 0.50 | 2.68 ± 0.18 | 9.1 ± 0.7 |
| Blending, trees only | 0.941 ± 0.012 | 3.93 ± 0.47 | 2.59 ± 0.16 | 8.9 ± 0.6 |
| Blending without deep ANN | 0.940 ± 0.011 | 3.97 ± 0.46 | 2.65 ± 0.16 | 9.0 ± 0.6 |
| Hybrid blending | 0.941 ± 0.012 | 3.92 ± 0.46 | 2.61 ± 0.14 | 8.8 ± 0.6 |
| Stacking (out-of-fold weights) | 0.943 ± 0.012 | 3.84 ± 0.49 | 2.56 ± 0.17 | 8.7 ± 0.7 |

### Mixture-grouped cross-validation

The mean RMSE of every model increased when mixtures were kept together. Extra trees became the most accurate single model (4.99 MPa), followed by gradient boosting (5.05 MPa), XGBoost (5.21 MPa) and the deep ANN (5.25 MPa). Hybrid blending reached an RMSE of 4.82 MPa and an R² of 0.909. The simple average (4.82 MPa) and stacking (4.80 MPa) gave practically the same RMSE. Extra trees had the lowest MAE of all models (3.30 MPa).

**Table 3. Test performance with mixture-grouped cross-validation (mean ± SD of 15 folds)**

| Model | R² | RMSE (MPa) | MAE (MPa) | MAPE (%) |
|---|---|---|---|---|
| Ridge regression | 0.805 ± 0.026 | 7.10 ± 0.56 | 5.56 ± 0.39 | 20.2 ± 1.6 |
| k-nearest neighbours | 0.858 ± 0.034 | 6.05 ± 0.82 | 4.15 ± 0.57 | 14.1 ± 1.6 |
| Support vector regression | 0.874 ± 0.028 | 5.69 ± 0.66 | 3.99 ± 0.42 | 13.2 ± 1.8 |
| Random forest | 0.892 ± 0.025 | 5.27 ± 0.66 | 3.74 ± 0.47 | 12.8 ± 1.4 |
| Extra trees | 0.903 ± 0.023 | 4.99 ± 0.64 | 3.30 ± 0.44 | 11.1 ± 1.2 |
| Gradient boosting | 0.901 ± 0.026 | 5.05 ± 0.70 | 3.58 ± 0.47 | 11.8 ± 1.4 |
| XGBoost | 0.895 ± 0.021 | 5.21 ± 0.57 | 3.74 ± 0.42 | 12.4 ± 1.3 |
| Shallow ANN | 0.871 ± 0.038 | 5.74 ± 0.88 | 4.25 ± 0.65 | 14.2 ± 1.8 |
| Deep ANN | 0.892 ± 0.037 | 5.25 ± 0.95 | 3.72 ± 0.60 | 12.2 ± 1.8 |
| Simple average | 0.910 ± 0.022 | 4.82 ± 0.65 | 3.40 ± 0.42 | 11.2 ± 1.3 |
| Blending, trees only | 0.905 ± 0.020 | 4.94 ± 0.56 | 3.42 ± 0.42 | 11.4 ± 1.4 |
| Blending without deep ANN | 0.906 ± 0.020 | 4.91 ± 0.57 | 3.43 ± 0.41 | 11.4 ± 1.5 |
| Hybrid blending | 0.909 ± 0.022 | 4.82 ± 0.62 | 3.38 ± 0.37 | 11.2 ± 1.3 |
| Stacking (out-of-fold weights) | 0.910 ± 0.023 | 4.80 ± 0.66 | 3.37 ± 0.43 | 11.1 ± 1.3 |

The size of the increase depended on the model. It was 1.7% for ridge regression, 8.8% for extra trees, 19.2% for the deep ANN, 22.9% for hybrid blending, 28.0% for gradient boosting and 31.0% for XGBoost.

*Figure 1. RMSE of all models under the two validation protocols* (see the Word or PDF version for the image)

*Figure 2. Measured and predicted strength for hybrid blending (first repetition)* (see the Word or PDF version for the image)

### Mixtures seen and not seen in training

On average, 73.5% of the test records in the record-wise folds belonged to a mixture that was also in the training data. For hybrid blending, the RMSE was 3.52 MPa for these records and 4.80 MPa for records of new mixtures. The second value is close to the 4.82 MPa obtained with grouped folds. The deep ANN showed the largest difference of the four models examined, whereas extra trees showed none.

**Table 4. RMSE inside the record-wise test folds, by whether the mixture also occurred in the training data**

| Model | Mixture seen in training (MPa) | Mixture new (MPa) |
|---|---|---|
| Extra trees | 4.56 ± 0.44 | 4.54 ± 1.41 |
| XGBoost | 3.55 ± 0.44 | 4.87 ± 1.05 |
| Deep ANN | 3.77 ± 0.44 | 5.71 ± 1.24 |
| Hybrid blending | 3.52 ± 0.44 | 4.80 ± 1.03 |

### Statistical comparison

For new mixtures, hybrid blending was significantly more accurate than ridge regression, k-nearest neighbours and support vector regression. Its advantages over extra trees, gradient boosting, XGBoost, random forest and both ANNs were not significant after adjustment. The differences from the four alternative combinations were between -0.02 and 0.12 MPa, and none was significant.

**Table 5. RMSE of each model minus RMSE of hybrid blending (corrected resampled t-test, Holm-adjusted p)**

| Model | Record-wise difference (MPa) | p | Mixture-grouped difference (MPa) | p (grouped) |
|---|---|---|---|---|
| Ridge regression | 3.06 | <0.001 | 2.28 | <0.001 |
| k-nearest neighbours | 1.52 | <0.001 | 1.23 | 0.003 |
| Support vector regression | 1.00 | <0.001 | 0.87 | 0.010 |
| Random forest | 0.74 | 0.001 | 0.45 | 0.142 |
| Extra trees | 0.67 | 0.002 | 0.17 | 1.000 |
| Gradient boosting | 0.02 | 1.000 | 0.23 | 1.000 |
| XGBoost | 0.05 | 1.000 | 0.39 | 0.093 |
| Shallow ANN | 0.75 | 0.002 | 0.91 | 0.082 |
| Deep ANN | 0.48 | 0.027 | 0.43 | 1.000 |
| Simple average | 0.06 | 1.000 | 0.00 | 1.000 |
| Blending, trees only | 0.01 | 1.000 | 0.12 | 1.000 |
| Blending without deep ANN | 0.05 | 1.000 | 0.09 | 1.000 |
| Stacking (out-of-fold weights) | -0.08 | 1.000 | -0.02 | 1.000 |

### Composition of the ensemble

Removing the deep ANN raised the grouped RMSE of blending from 4.82 to 4.91 MPa. This difference of 0.09 MPa was not significant. The deep ANN received a mean weight of 0.22 under the grouped protocol and a non-zero weight in 10 of 15 folds. The weights varied strongly between folds, with standard deviations about as large as the means.

**Table 6. Blending weights (mean ± SD of 15 folds)**

| Base model | Record-wise | Mixture-grouped | Folds with a non-zero weight (grouped) |
|---|---|---|---|
| Support vector regression | 0.13 ± 0.16 | 0.07 ± 0.11 | 8 of 15 |
| Random forest | 0.02 ± 0.04 | 0.03 ± 0.11 | 2 of 15 |
| Extra trees | 0.08 ± 0.09 | 0.25 ± 0.20 | 12 of 15 |
| Gradient boosting | 0.39 ± 0.30 | 0.19 ± 0.20 | 11 of 15 |
| XGBoost | 0.25 ± 0.23 | 0.23 ± 0.27 | 10 of 15 |
| Deep ANN | 0.13 ± 0.14 | 0.22 ± 0.22 | 10 of 15 |

### Influential inputs

Cement content and age had the largest influence on the predictions for new mixtures. Shuffling them raised the RMSE by 12.09 and 10.09 MPa. Slag (6.65 MPa), water (3.18 MPa) and fly ash (3.11 MPa) followed. The aggregates and the superplasticizer had little influence.

*Figure 3. Influence of each input on hybrid blending for new mixtures (mean ± SD of 15 folds)* (see the Word or PDF version for the image)

### Errors by strength level

The MAE of hybrid blending increased with strength, from 2.24 MPa below 20 MPa to 6.67 MPa at 60 MPa and above. Low strengths were overestimated by 1.33 MPa on average, and the highest strengths were underestimated by 4.96 MPa.

**Table 7. Errors of hybrid blending for new mixtures, by measured strength**

| Strength (MPa) | Records | MAE (MPa) | Mean error, predicted − measured (MPa) |
|---|---|---|---|
| 0–20 | 196 | 2.24 | +1.33 |
| 20–40 | 449 | 3.07 | +0.94 |
| 40–60 | 281 | 3.78 | -1.17 |
| 60 and above | 79 | 6.67 | -4.96 |

## Discussion

### Effect of the validation protocol

The first hypothesis is supported: every model had a higher mean error when mixtures were kept together. The two XGBoost results, 3.97 and 5.21 MPa, can be compared with the 3.94 and 5.78 MPa reported earlier for the same dataset (Alshamrani, 2026). The record-wise values almost agree. Our grouped value is lower, which may be due to the derived inputs, the share of data used for training or the tuning grid. The conclusion is the same: record-wise validation makes this dataset look easier than it is for new mixtures.

The protocol also changed the ranking. Gradient boosting was the best single model with record-wise folds, and extra trees with grouped folds. A plausible reason is that boosting and the deep ANN fit the strength development of individual mixtures closely, which helps only when the same mixture appears again. A study that uses only record-wise validation may therefore choose a model for the wrong reason.

Published errors on this dataset should be read with this in mind. Values such as an RMSE of 3.06 MPa (Elshaarawy et al., 2024) or 4.071 MPa (Ansary, 2026a) cannot be compared directly with grouped results unless it is known how the mixtures were divided.

### Value of hybrid blending

The second hypothesis is supported only in part. Hybrid blending had a lower mean RMSE than each of its six base models, and it was more accurate than extra trees, the best of them, in 11 of 15 folds. The adjusted tests, however, do not allow the conclusion that it is better than the tree ensembles or the deep ANN. This agrees with the earlier finding that the difference between stacking and XGBoost was small and uncertain (Alshamrani, 2026).

Learned weights gave no benefit over a simple average. The blending part contains only about 160 records, and the base models make similar predictions, so the weights are poorly determined. For a dataset of this size, a simple average of diverse and well-tuned models is easier to justify than a more complex combination. The practical benefit of combining models is lower risk: the ensemble was close to the best model under both protocols, while the best single model was different in each.

### Contribution of the deep ANN

The third hypothesis is not supported. The deep ANN was more accurate than the shallow one under both protocols, but it did not exceed the best tree ensembles. Its effect on the ensemble was in the expected direction but too small to separate from random variation. With about 340 different mixtures in each training set, there may be too little variety for depth to be an advantage.

### Engineering interpretation

The importance of cement and age is consistent with earlier explainable models (Abioye et al., 2025; Elshaarawy et al., 2024; Mustapha et al., 2024). Water had a smaller effect than its engineering importance suggests. Its influence is partly shared with the binder amounts through the water–binder ratio, and shuffling one input at a time also creates mixtures that would not be made in practice.

Underestimating high strengths is conservative for safety but could lead to unnecessary cement use. Overestimating low strengths is less favourable. An MAE of 3.38 MPa for new mixtures may be acceptable for choosing trial mixtures, but it does not replace testing.

## Limitations

This study has several limitations.

- All data come from one public dataset. Validation with independent laboratory or production data was not carried out, so the results do not show how the models would perform with other materials.

- The dataset does not describe cement type, aggregate properties, curing or specimen details, and these cannot be considered by the models.

- Mixtures were grouped only when all seven ingredient amounts were identical. Very similar mixtures can still be divided between training and test data, so the grouped errors may also be somewhat optimistic.

- The comparison of seen and new mixtures inside record-wise folds is not controlled. The two groups differ in age and in the number of records per mixture.

- The hyperparameter grids were small, and each ANN was trained with one random seed. Larger networks, other architectures or averaging over seeds could change the result for the deep ANN.

- With 15 overlapping folds, the corrected test has limited power. A non-significant difference does not prove that two models are equally accurate.

- Only 79 records have a strength of 60 MPa or more, so the errors in this range are less certain.

## Future Research Directions

Future studies should test the ensemble on independent datasets and on mixtures from other laboratories. Grouping by source or by similar mixtures would give a stricter test than the one used here. More data on high-strength concrete are needed to reduce the bias at 60 MPa and above. Prediction intervals, for example from conformal methods (Tamuly & Nava, 2025), would tell engineers how far a single prediction can be trusted. For neural networks, training on larger combined datasets or adding known physical relations may be more useful than additional depth.

## Conclusion

This study compared single machine learning models, shallow and deep ANNs and a hybrid blending ensemble for predicting concrete compressive strength, using both record-wise and mixture-grouped cross-validation.

- Keeping all records of a mixture together increased the RMSE of hybrid blending from 3.92 to 4.82 MPa and changed the best single model from gradient boosting to extra trees.

- For new mixtures, hybrid blending had a lower mean RMSE than every single model. Its advantage over the tree ensembles and the deep ANN was not statistically significant, and a simple average was equally accurate.

- The deep ANN was more accurate than the shallow ANN but lowered the error of the ensemble by only 0.09 MPa, which was not significant.

- Cement content and age were the most influential inputs. Errors were largest at 60 MPa and above, where strength was underestimated.

The way the data are divided had a greater effect on the reported accuracy than the choice between the leading models. We recommend mixture-grouped validation for models that are intended for new mixtures, and a simple average as a baseline for any proposed hybrid ensemble.

### Declarations

**Data and code availability.** The dataset is public (Yeh, 1998a). [MISSING: where the authors will share the analysis code]

**Use of generative AI.** The literature search, analysis code and draft text were prepared with the help of Claude (Anthropic). [MISSING: the authors' confirmation that they have checked and take responsibility for the content]

**Funding and competing interests.** [MISSING: funding and competing interests statement]

## References

Abioye, S. O., Babatunde, Y. O., Abikoye, O. A., Shaibu, A. N., & Bankole, B. J. (2025). Optimized machine learning algorithms with SHAP analysis for predicting compressive strength in high-performance concrete. *AI in Civil Engineering*, *4*(1), 16. https://doi.org/10.1007/s43503-025-00061-x

Alshamrani, S. A. (2026). Prediction of concrete compressive strength using machine learning: A mixture-grouped comparison of Random Forest, XGBoost, Hybrid, and Stacking models. *Materials Today Communications*, *57*, 116577. https://doi.org/10.1016/j.mtcomm.2026.116577

Ansary, M. S. (2026a). A hybrid stacking ensemble framework with domain-informed feature engineering for accurate prediction of concrete compressive strength. *Discover Civil Engineering*, *3*(1), 272. https://doi.org/10.1007/s44290-026-00667-9

Ansary, M. S. (2026b). Physics‐Informed and Uncertainty‐Aware Stacking Ensemble for Robust Prediction of Concrete Compressive Strength. *Shock and Vibration*, *2026*(1), 3817773. https://doi.org/10.1155/vib/3817773

Breiman, L. (1996). Stacked regressions. *Machine Learning*, *24*(1), 49–64. https://doi.org/10.1007/bf00117832

Breiman, L. (2001). Random Forests. *Machine Learning*, *45*(1), 5–32. https://doi.org/10.1023/a:1010933404324

Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794. https://doi.org/10.1145/2939672.2939785

Choi, J.-H., Kim, D., Ko, M.-S., Lee, D.-E., Wi, K., & Lee, H.-S. (2023). Compressive strength prediction of ternary-blended concrete using deep neural network with tuned hyperparameters. *Journal of Building Engineering*, *75*, 107004. https://doi.org/10.1016/j.jobe.2023.107004

Chopra, P., Sharma, R. K., Kumar, M., & Chopra, T. (2018). Comparison of Machine Learning Techniques for the Prediction of Compressive Strength of Concrete. *Advances in Civil Engineering*, *2018*(1), 5481705. https://doi.org/10.1155/2018/5481705

Cihan, M. T. (2019). Prediction of Concrete Compressive Strength and Slump by Machine Learning Methods. *Advances in Civil Engineering*, *2019*(1), 3069046. https://doi.org/10.1155/2019/3069046

Dewangan, A., Paruthi, S., Tipu, R. K., Jain, N., Gulia, R., Saini, S., & Sharma, N. (2026). Explainable and uncertainty-calibrated stacked ensemble for predicting compressive strength of blended cementitious concrete. *Scientific Reports*, *16*(1), 38098. https://doi.org/10.1038/s41598-026-71534-x

Ekanayake, I. U., Meddage, D. P. P., & Rathnayake, U. (2022). A novel approach to explain the black-box nature of machine learning in compressive strength predictions of concrete using Shapley additive explanations (SHAP). *Case Studies in Construction Materials*, *16*, e01059. https://doi.org/10.1016/j.cscm.2022.e01059

Elshaarawy, M. K., Alsaadawi, M. M., & Hamed, A. K. (2024). Machine learning and interactive GUI for concrete compressive strength prediction. *Scientific Reports*, *14*(1), 16694. https://doi.org/10.1038/s41598-024-66957-3

Feng, D.-C., Liu, Z.-T., Wang, X.-D., Chen, Y., Chang, J.-Q., Wei, D.-F., & Jiang, Z.-M. (2020). Machine learning-based compressive strength prediction for concrete: An adaptive boosting approach. *Construction and Building Materials*, *230*, 117000. https://doi.org/10.1016/j.conbuildmat.2019.117000

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, *29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451

Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, *63*(1), 3–42. https://doi.org/10.1007/s10994-006-6226-1

Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, *4*(9), 100804. https://doi.org/10.1016/j.patter.2023.100804

Kasperkiewicz, J., Racz, J., & Dubrawski, A. (1995). HPC Strength Prediction Using Artificial Neural Network. *Journal of Computing in Civil Engineering*, *9*(4), 279–284. https://doi.org/10.1061/(asce)0887-3801(1995)9:4(279)

Kingma, D. P., & Ba, J. (2014). Adam: A Method for Stochastic Optimization. arXiv. https://doi.org/10.48550/arxiv.1412.6980

Li, Q., & Wang, X. (2025). Bayesian optimization of stacking ensemble learning model for HPC compressive strength prediction. *Expert Systems with Applications*, *288*, 128281. https://doi.org/10.1016/j.eswa.2025.128281

Li, Z., Yoon, J., Zhang, R., Rajabipour, F., Srubar III, W. V., Dabo, I., & Radlińska, A. (2022). Machine learning in concrete science: applications, challenges, and best practices. *npj Computational Materials*, *8*(1), 127. https://doi.org/10.1038/s41524-022-00810-x

Mardani, A., Turkmen, H., Ünverdi, M., Burukanli, M., Sermet, F., & Pacal, I. (2026). Predicting the Strength of Concrete with Unseen Combinations of Supplementary Cementitious Materials: Binder-System Holdout Validation of a Physics-Informed Hybrid Model. *Buildings*, *16*(24), 4988. https://doi.org/10.3390/buildings16244988

Mustapha, I. B., Abdulkareem, M., Jassam, T. M., AlAteah, A. H., Al-Sodani, K. A. A., Al-Tholaia, M. M. H., Nabus, H., Alih, S. C., Abdulkareem, Z., & Ganiyu, A. (2024). Comparative Analysis of Gradient-Boosting Ensembles for Estimation of Compressive Strength of Quaternary Blend Concrete. *International Journal of Concrete Structures and Materials*, *18*(1), 20. https://doi.org/10.1186/s40069-023-00653-w

Nadeau, C., & Bengio, Y. (2003). Inference for the Generalization Error. *Machine Learning*, *52*(3), 239–281. https://doi.org/10.1023/a:1024068626366

Naved, M., Asim, M., & Ahmad, T. (2024). Prediction of concrete compressive strength using deep neural networks based on hyperparameter optimization. *Cogent Engineering*, *11*(1), 2297491. https://doi.org/10.1080/23311916.2023.2297491

Nguyen, T., Kashani, A., Ngo, T., & Bordas, S. (2019). Deep neural network with high-order neuron for the prediction of foamed concrete strength. *Computer-Aided Civil and Infrastructure Engineering*, *34*(4), 316–332. https://doi.org/10.1111/mice.12422

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Müller, A., Nothman, J., Louppe, G., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2012). Scikit-learn: Machine Learning in Python. arXiv. https://doi.org/10.48550/arxiv.1201.0490

Sah, A. K., & Hong, Y.-M. (2024). Performance Comparison of Machine Learning Models for Concrete Compressive Strength Prediction. *Materials*, *17*(9), 2075. https://doi.org/10.3390/ma17092075

Sasse, L., Nicolaisen-Sobesky, E., Dukart, J., Eickhoff, S. B., Götz, M., Hamdan, S., Komeyer, V., Kulkarni, A., Lahnakoski, J. M., Love, B. C., Raimondo, F., & Patil, K. R. (2025). Overview of leakage scenarios in supervised machine learning. *Journal of Big Data*, *12*(1), 135. https://doi.org/10.1186/s40537-025-01193-8

Smola, A. J., & Schölkopf, B. (2004). A tutorial on support vector regression. *Statistics and Computing*, *14*(3), 199–222. https://doi.org/10.1023/b:stco.0000035301.49549.88

Tamuly, P., & Nava, V. (2025). Machine learning based conformal predictors for uncertainty-aware compressive strength estimation of concrete. *Construction and Building Materials*, *487*, 141844. https://doi.org/10.1016/j.conbuildmat.2025.141844

Thang, V. L., & Nguyen, D. S. (2026). Data redundancy, train–test leakage, and cross-source generalization in machine-learning prediction of fly ash concrete compressive strength. *Engineering Research Express*, *8*(22), 225106. https://doi.org/10.1088/2631-8695/aec1be

Ukhalkar, P. (2026). Concrete strength: leakage-aware validation and conformal intervals: Replication package. Zenodo. https://doi.org/10.5281/zenodo.24869363

Ullah, M. S., & Qamar, L. (2026). Study-Disjoint Machine Learning for Concrete Compressive Strength. *International Journal of Research Publication and Reviews*, *7*(9), 2679–2687. https://doi.org/10.55248/gengpi.07.0926.2923

Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, *5*(2), 241–259. https://doi.org/10.1016/s0893-6080(05)80023-1

Yeh, I.-C. (1998a). Concrete Compressive Strength. UCI Machine Learning Repository. https://doi.org/10.24432/c5pk67

Yeh, I.-C. (1999). Design of High-Performance Concrete Mixture Using Neural Networks and Nonlinear Programming. *Journal of Computing in Civil Engineering*, *13*(1), 36–42. https://doi.org/10.1061/(asce)0887-3801(1999)13:1(36)

Yeh, I. C. (1998b). Modeling of strength of high-performance concrete using artificial neural networks. *Cement and Concrete Research*, *28*(12), 1797–1808. https://doi.org/10.1016/s0008-8846(98)00165-3

Ziolkowski, P. (2025). Influence of Optimization Algorithms and Computational Complexity on Concrete Compressive Strength Prediction Machine Learning Models for Concrete Mix Design. *Materials*, *18*(6), 1386. https://doi.org/10.3390/ma18061386
