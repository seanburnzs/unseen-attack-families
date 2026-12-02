# AI-assistance log

This log describes where and how we used generative AI tools in the project. We
checked every AI suggestion ourselves before using it, and all numbers in the
paper come from our own saved result files.

## 1. Choosing the topic, questions and data

We used AI early on to help choose a general research topic, draft possible
research questions and find a suitable dataset. Our research methods class helped
a lot here: earlier in the semester it covered literature-review methods both with
and without AI, and we applied those skills to settle on our questions and on
UNSW-NB15.

## 2. Choosing the models

We also asked AI which models suited our research questions. We reached the same
conclusions without it, which we expected: once we had narrowed the work down to a
few key papers, we could read which models they used, so working from the same
papers naturally led to the same models.

## 3. Code and experiments

We used AI to help debug the experiment scripts (the KNN reconstruction, the CNN–BiLSTM adaptation, 
the all-family control runs and the analysis scripts), and to write tests. The assistant also 
cross-checked every table value in the paper against the saved result files. We set the 
protocol (family holdouts, the 1% validation false-positive target and the TTL ablation) ourselves.

## 4. Repo and Formatting

We used AI to help format the README and ensure the repo has all necessary files, since we worked on much of this asynchronously. We reviewed every output, and the findings and conclusions are our own.

## What AI did not do

- It did not produce or change any experimental result. Every number comes from our
  scripts we ran on the dataset.
- It did not decide the research questions on its own; we used it early on for finding papers,
  and proposing topics and questions as well as datasets, and checked its suggestions against the papers we read.
