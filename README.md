# Data Analytics Portfolio

I'm Xianyi Chai, a senior studying statistics and economics at Washington University in St. Louis. This portfolio brings together selected class projects and an independent study, covering sports analytics, statistical modeling, and machine learning.

For sports analytics, start with the MLS attendance paper. For a look at my Python code, see Bug Detective.

## What drives MLS attendance?

[Paper](MLS%20research%20paper.pdf) · Stata · ECON 3150

As a soccer fan, I wanted to understand why some MLS clubs draw larger crowds than others. I combined attendance data from the 2024 and 2025 seasons with local income, population, league rank, and whether each club had a star player. I then fit a log-linear regression.

None of the predictors was statistically significant at the 5% level, and the adjusted R² was 0.0001. The estimated coefficient for population was slightly negative. With only 59 team-seasons, I couldn't draw firm conclusions about these relationships. I'd like to extend the analysis to more seasons and include ticket prices and stadium location.

## Bug Detective: can practice predict debugging?

[Report](Bug%20Detective%20report%2012.20%20XC.docx) · Python (pandas, scikit-learn) · independent study

Students practiced with an AI tutor, then had to fix a piece of buggy code. I took the raw logs from 44 students, turned them into measures like how often the tutor accepted their answers, and used random forests to predict whether students could fix the code on their own.

I compared ten models against a baseline that always predicted the most common outcome. Only the model using time to first attempt and time between attempts beat that baseline, with 55% accuracy compared with 45%. It still missed many students who failed the post-test, so I wouldn't rely on it to decide who needs help.

The code runs in this order:

1. [`prepare.py`](prepare.py) turns the raw logs into tables
2. [`models.py`](models.py) runs the ten models with 5-fold cross-validation, repeated five times
3. [`summary.py`](summary.py) prints the numbers I used in the report

The student logs are not in this repo, so the scripts won't run as they are.

## How well do language models follow instructions?

[Report](SDS%204210%20Final%20project%20report.pdf) · [Code](SDS_4210_Final_project.Rmd) · R · SDS 4210, with Jincan Li and Qizhou Xie

IFEval is a benchmark that checks whether a model follows rules like "don't use commas" or "write at least 300 words". We looked at 122 models on 534 prompts to see what the overall score hides.

- First place is clear, but many of the spots right below it are too close to call.
- Two models can have the same score and very different weak spots. Upper and lower case rules were the hardest, even for top models.
- More rules in one prompt means more failures: 70% success with one rule, 43% with three.
- Our best model for predicting whether a prompt would be passed was a random forest (AUC 0.889), only a little better than logistic regression (0.882).

To run the code you need the two OpenEval CSV files named at the top of the Rmd. They aren't in this repo. The clustering in the Rmd is also set up differently from the PDF, so that part won't match exactly.

## What is linked to a horse's breathing rate?

[Report with code](SDS4030_Horse%20Final%20Project_vF.pdf) · R · SDS 4030, with Shuyu Cao and Christine Mo

We had clinical data on 240 horses and used it to work through a lot of regression methods: robust standard errors, bootstrap, permutation tests, mixed effects, ridge and lasso, and multiple testing corrections.

Pulse and temperature held up when we rechecked the basic model with robust errors and the bootstrap. Once we added the other clinical variables, age had the strongest evidence. One of our methods (iteratively reweighted least squares) never converged, so we went with robust standard errors instead.

## California housing prices

[Report](SDS4310%20Final%20Report.pdf) · Regression · SDS 4310

A linear regression on 20,640 census tracts from the 1990 California census. It explains about 64% of the variation in house values, and income is the strongest predictor.

Most of the work was checking what was wrong with the model. House values are capped at $500,001, the residuals are not normal, and a Box-Cox transformation didn't fix it.

## Health in Illinois, Indiana and Wisconsin

[Essay](ECON3320%20Health%20Economics%20essay%20%281%29.pdf) · ECON 3320, with Tony Lu

We compared the three states on health outcomes, access to care, insurance and spending, mostly from 2010 to 2023, and talked about which policies might explain the gaps. Indiana ranked lowest on most of the health measures we examined. The policy explanations are our reading of the trends, not something we tested.
