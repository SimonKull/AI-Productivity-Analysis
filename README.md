# AI-Driven Productivity Gains

## Predicting Estimated Productivity Gains from Generative AI Across Occupational Tasks

A Comparative Analysis of Machine Learning Regression Models

**Author:** Simon Kull  

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SimonKull/AI-Productivity-Analysis/blob/main/Simon_Kull_DSC201_Final_Project_AI_Productivity.ipynb)
---

## 1. Project Background

Generative Artificial Intelligence (GenAI) is increasingly transforming the way people perform their daily work. However, potential productivity gains vary significantly depending on the characteristics of individual professional tasks.

Organizations face the challenge of identifying which tasks offer the greatest potential for AI-driven productivity improvements. Implementing AI without understanding these differences can result in inefficient resource allocation, unrealistic expectations, and unnecessary investments.

This project investigates which occupational task characteristics are associated with higher estimated productivity gains and how accurately these gains can be predicted using machine learning regression models.

The findings are particularly relevant for IT service providers, consulting firms, and other knowledge-intensive organizations.

## 2. Dataset Information

The project uses the Anthropic Economic Index, which contains aggregated real-world AI usage data based on interactions with Claude.

| Attribute | Description |
|---|---|
| Dataset | Anthropic Economic Index |
| Data Source | Anthropic First-Party API |
| Release Date | June 26, 2026 |
| Selected Period | May 2026 |
| Geographic Scope | Global |
| Original Dataset | 491,705 rows |
| Final Dataset | 2,290 occupational tasks |
| Input Features | 45 numerical features |
| Target Variable | Estimated AI Productivity Speedup |

The target variable was calculated by dividing the estimated task completion time without AI by the estimated completion time with AI, after converting both values into minutes.

**Productivity Speedup = (Time Without AI in Hours × 60) / Time With AI in Minutes**

The time-related variables used to calculate the target were excluded from the input features to prevent data leakage.

## 3. Research Objectives and Questions

The primary research objective is to identify the characteristics of professional tasks associated with higher estimated productivity gains from GenAI and evaluate the predictive performance of different machine learning regression models.

The project addresses four research questions:

1. Which characteristics of professional tasks are most strongly associated with higher estimated productivity gains from GenAI?

2. Which of the four regression models offers the highest predictive accuracy and stability?

3. How does Principal Component Analysis (PCA), while retaining at least 95% of the explained variance, affect predictive performance and stability?

4. Which input features contribute most significantly to the predictions, and how can these insights help organizations prioritize the deployment of GenAI?

## 4. Research Methodology

Four machine learning regression models were implemented and compared:

- Multiple Linear Regression
- Random Forest Regression
- Extreme Gradient Boosting (XGBoost)
- Support Vector Regression (SVR)

Each model was evaluated both with and without Principal Component Analysis (PCA).

The experimental framework includes:

- Exploratory data analysis and data cleaning
- Feature selection and preprocessing
- Modular Python programming
- 80/20 training and testing splits
- Median imputation and feature scaling
- PCA retaining at least 95% of explained variance
- Hyperparameter optimization using RandomizedSearchCV
- Five-fold cross-validation
- Ten replications using different random seeds
- Eight model configurations
- 80 modeling experiments in total
- Feature importance and permutation importance analysis

Model performance was evaluated using RMSE, MAPE, and R².

## 5. Key Findings

### Best-Performing Model

XGBoost without PCA achieved the best average test performance across all three evaluation metrics.

| Evaluation Metric | Result |
|---|---:|
| Mean Test RMSE | 5.6474 |
| Mean Test MAPE | 29.30% |
| Mean Test R² | 0.6185 |
| Test RMSE Standard Deviation | 0.3971 |

### Impact of PCA

PCA reduced the original 45 input features to 35 principal components, representing a dimensionality reduction of approximately 22.22%.

However, PCA negatively affected the average predictive performance of all four regression models.

For this dataset, retaining the original input features proved more beneficial in terms of predictive accuracy and interpretability.

### Most Influential Features

Three input features consistently ranked among the most important predictors:

- AI autonomy
- Capabilities exclusive to humans
- Digital artifacts within applications or websites

AI autonomy was particularly influential. Randomly permuting this feature increased the XGBoost model's mean test RMSE by approximately 31.10%.

These findings represent statistical associations and predictive relevance rather than causal relationships.

## 6. Practical Business Implications

The findings can support organizations in:

- Identifying promising AI application opportunities
- Prioritizing AI pilot projects
- Optimizing existing business processes
- Supporting informed AI investment decisions
- Identifying opportunities for AI-enabled services

The final XGBoost model demonstrates how machine learning can support the estimation of potential productivity gains across occupational tasks.

However, the model should serve as a decision-support tool rather than replace human judgment.

## 7. Limitations and Ethical Considerations

The target variable is based on estimated rather than experimentally measured task completion times.

Additional limitations include:

- Limited generalizability to other AI systems and industries
- Potential sampling and representation bias
- Potential model overfitting
- Rapidly changing AI capabilities
- Remaining prediction errors
- Limited availability of certain input features

Ethical considerations include algorithmic fairness, data privacy, model transparency, workforce implications, and responsible human oversight.

Future research should incorporate experimentally measured productivity data, additional datasets, independent model validation, and enhanced model explainability.

## 8. Technologies and Libraries

- Python
- Google Colab
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost

## 9. Project Notebook

The complete Jupyter Notebook, including all source code, visualizations, experimental results, and detailed interpretations, is available in this repository.

The dataset is loaded directly from Hugging Face, eliminating the need to download it manually.

## 10. References

- [Anthropic Economic Index – Dataset](https://huggingface.co/datasets/Anthropic/EconomicIndex/tree/main/release_2026_06_26/data)
- [Anthropic Economic Index – CSV File](https://huggingface.co/datasets/Anthropic/EconomicIndex/blob/main/release_2026_06_26/data/aei_1p_api_2026-06-26.csv)
- [Anthropic Economic Index – Data Documentation](https://huggingface.co/datasets/Anthropic/EconomicIndex/blob/main/release_2026_06_26/data_documentation.md)
- [Anthropic Economic Index – June 2026 Report](https://www.anthropic.com/research/economic-index-june-2026-report)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
