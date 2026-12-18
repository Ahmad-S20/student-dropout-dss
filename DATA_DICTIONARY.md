# Data dictionary

**Source:** UCI Machine Learning Repository, dataset #697, *Predict Students' Dropout and Academic Success*
(Realinho, Machado, Baptista & Martins, 2022). https://archive.ics.uci.edu/dataset/697
4,424 undergraduate students from a Portuguese polytechnic institution, enrolled 2008/09 – 2018/19.
The full list of numeric codes for each categorical column is on the UCI page.
`results/01_data_dictionary_auto.csv` holds the exact types and ranges computed from the file.

| Feature | Type | Meaning | Used? |
|---|---|---|---|
| Marital status | categorical code | 1 single, 2 married, … | yes (one-hot) |
| Application mode | categorical code | how the student applied (general phase, over-23, transfer, …) | yes (one-hot) |
| Application order | ordinal 0–9 | preference rank of this course in the application | yes |
| Course | categorical code | degree programme | yes (one-hot) |
| Daytime/evening attendance | binary | 1 daytime, 0 evening | yes |
| Previous qualification | categorical code | highest education before enrolling | yes (one-hot) |
| Previous qualification (grade) | numeric 0–200 | grade of previous qualification | yes |
| Nacionality | categorical code | nationality (spelled this way in the file) | yes (one-hot) |
| Mother's / Father's qualification | categorical code | parents' education level | yes (one-hot) |
| Mother's / Father's occupation | categorical code | parents' occupation | yes (one-hot) |
| Admission grade | numeric 0–200 | admission exam grade | yes |
| Displaced | binary | lives away from home | yes |
| Educational special needs | binary | | yes |
| Debtor | binary | owes money to the institution | yes |
| Tuition fees up to date | binary | | yes |
| Gender | binary | 1 male, 0 female | yes |
| Scholarship holder | binary | | yes |
| Age at enrollment | numeric | years | yes |
| International | binary | | yes |
| Curricular units 1st sem (credited / enrolled / evaluations / approved / grade / without evaluations) | numeric | 1st-semester academic results; grade 0–20 (0 = nothing graded) | yes |
| Curricular units 2nd sem (same 6) | numeric | 2nd-semester results | **NO — leakage** (not known at decision time) |
| Unemployment rate, Inflation rate, GDP | numeric | Portuguese economy in the enrollment year | yes |
| **Target** | class | Dropout / Graduate / Enrolled | → **1 = Dropout, 0 = Graduate**, Enrolled removed |

Categorical codes that appear fewer than 30 times in the training data are merged into one "infrequent" column by the one-hot encoder.
