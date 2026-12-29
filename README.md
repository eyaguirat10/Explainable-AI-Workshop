# Why would this customer leave?

A model that predicts whether a bank customer will leave, and explains each prediction in plain reasons.

![A 92% risk of leaving, and the reasons behind it](docs/screenshots/explanation.png)

**Made with** Python, scikit-learn, TensorFlow, LIME and SHAP.

## Try it

Download the repository and open `demo/index.html` in a browser. There is nothing to install. The customers come from the public churn dataset and the reasons were computed with LIME.

## What the notebook compares

| Model | How it is explained | Test accuracy |
|---|---|---|
| Logistic regression | Its own coefficients | 82% |
| Random forest | Feature importance, then LIME for one customer | 86% |
| Neural network | SHAP, for the whole model and for one customer | 86% |

Measured on 2,000 customers the models had never seen. About 20% of customers leave, so 80% accuracy is the starting point, not zero.

## What it shows

- **Age** matters most. Older customers leave more often.
- **Being inactive** and having **three or more products** push the risk up.
- **Salary** changes very little for a single customer.

## One thing to know

In the notebook, one ROC curve scores the random forest on scaled data although it was trained on unscaled data. That curve shows an AUC near 0.5. On matching data the AUC is 0.86.

## Run it

Open `Notebook_XAI_Eya_Guirat_4DS10.ipynb` in Google Colab and add the dataset as `churn_problem.csv` (10,000 customers, also known as Churn_Modelling).
