# Learning A/B Testing With a Mobile Game: A Complete Walkthrough

## SRM checks, z-tests, bootstrap, Bayesian analysis and power analysis, explained one step at a time

![](featured_image.png)

## Contents

1. [Summary](#summary)
2. [The Data](#the-data)
3. [Checking Data Quality](#checking-data-quality)
4. [Checking the Split (Sample Ratio Mismatch)](#checking-the-split-sample-ratio-mismatch)
5. [Finding and Removing Outliers](#finding-and-removing-outliers)
6. [The Business Problem, Hypotheses and Metrics](#the-business-problem-hypotheses-and-metrics)
7. [Comparing Retention Between the Groups](#comparing-retention-between-the-groups)
8. [Testing the Difference in Retention](#testing-the-difference-in-retention)
9. [How Big Is the Gap? Bootstrap Confidence Interval](#how-big-is-the-gap-bootstrap-confidence-interval)
10. [A Second View: Bayesian A/B Test](#a-second-view-bayesian-ab-test)
11. [Secondary Metric: Game Rounds (Mann-Whitney U Test)](#secondary-metric-game-rounds-mann-whitney-u-test)
12. [Power Analysis](#power-analysis)
13. [Conclusion](#conclusion)


The most meaningful way to learn something is to apply it to realistic cases. This is a case study on a synthetic dataset modelled on the Cookie Cats A/B test, with the goal of learning A/B testing.

Most tutorials on this topic pick one test and run with it. I wanted to do it differently. For each question I went through the main tests that could apply, checked what each one assumes, and dropped the ones that don’t fit (like McNemar’s test, which is for paired data, not independent groups). Then I ran the rest side by side: frequentist (the classic p-value tests), bootstrap, and Bayesian. The tests that suit the data ended up agreeing, so the choice of method came out of the comparison. My goal is to show how to choose a test, not just how to run one.

## Summary

* Question: Does moving the first gate from level 30 to level 40 change player retention?

* Main result: 7-day retention was 19.02% with gate_30 and 18.20% with gate_40, a drop of 0.82 points. The drop is unlikely to be luck (p = 0.0016), and the bootstrap puts the true drop between 0.32 and 1.32 points.

* Other metrics: 1-day retention and game rounds showed no significant difference.

* Decision: Keep the gate at level 30.

* Caveats: A mild imbalance in group sizes, no revenue data, and only 14 days of behavior.

## The Data

Let's first see the data we will be working with:

*A note on the data: it is synthetic. I generated it to mirror the structure and headline results of the well-known Cookie Cats A/B test (same group sizes, retention rates and skew in game rounds), so the analysis is easy to compare with other tutorials. No real player records are used, and the conclusions illustrate the method, not findings about the real game. The code that generates it is here: [https://github.com/MansiBramta/cookie-cats-synthetic-ab-test].*


![](supporting_images/excel_view.png)

The data imitates an experiment on a game called "Cookie Cats", collected for 14 days. Players play the game and move up to higher levels, but after a certain level they are given the option to wait for the next level or to pay extra to unlock it. This is called a gate, and it is at level 30 for some players and at level 40 for others.

We have "5 columns" and "90189 rows" here.

Here is what each column tells us:

1. userid: It is the unique user id given to each user.

2. version: It is the gate placement for each user.

3. sum_gamerounds: It is the number of game rounds played by each user in the first 14 days.

4. retention_1: Whether the player came back 1 day after downloading the game (True/False).

5. retention_7: Whether the player came back 7 days after downloading the game (True/False).

Now, the question we are applying the A/B test for is: is the retention higher when the gate is at level 30 or at level 40?

Some of the players were given the gate at level 30, mentioned as gate_30, and some at level 40, mentioned as gate_40, under version.

## Checking Data Quality

Before any further analysis let's analyse the data first:

```
print(df.isnull().sum())
print(df.duplicated("userid").sum())
print(df.duplicated().sum())
```
```
userid            0
version           0
sum_gamerounds    0
retention_1       0
retention_7       0

0
0
```

None of our columns has null values and we don’t have any duplicates in the data either.

Let's see what else our data could tell us.

```
df["sum_gamerounds"].describe()
```

count    90189.000000

*[Total number of players in our data]*

mean        51.897804

*[The average player played about 52 rounds in the game]*

std        195.078537

*[The spread in the number of rounds played is nearly four times the mean]*

min          0.000000

*[Some people never played the game after downloading it]*

25%          5.000000

*[Up to 25% of the players played 5 rounds or less]*


50%         16.000000

*[Half of the players played up to round 16 or less]*


75%         51.000000

*[75% of the players played up to 51 rounds or less]*


max      49854.000000

*[The maximum number of rounds played by a single player is 49,854]*


## Checking the Split (Sample Ratio Mismatch)


Next let’s see if our data is split fairly, with half of the players under gate_30 and half under gate_40.

```
df['version'].value_counts()
```
```
version
gate_40    45489
gate_30    44700
```
The split is not exactly 50/50, the difference is 789 players (about 0.9%), so we need to check whether this is just by chance.

That could be normal for random assignment, but let’s check with a test instead of guessing. This is the **sample ratio mismatch (SRM)** check.

We have the following options here:

1. Binomial Test: we have two categories to compare, so the question to answer is "did the random assignment produce approximately equal groups?"

2. Chi-square goodness of fit: We want groups of size 45,094.5 each for a perfect split, so this test “Compares observed counts against expected counts".

3. One Proportion Z-Test: This checks whether one observed proportion differs from a hypothesised proportion, such as 50%. But another thing to remember is that this test requires the sample proportion to be approximately normally distributed. Here our sample is large enough for the CLT to make this approximation hold.

4. G-Test (Likelihood Ratio Test): Similar purpose to the Chi-Square test, but uses likelihood ratios instead of squared differences.

5. McNemar's Test (Paired Data): Used for paired or dependent categorical data. Our players belong to independent groups, so McNemar's test is not appropriate.

6. Bayesian A/B Test (Beta-Binomial): It mainly asks "What is the probability that the actual assignment proportion is close to 50%, given our observed data?"

So the good approach here will be to go for all the options except McNemar’s Test (Paired Data). These are different ways of answering the same question, so we will run them to see whether they agree.

Before looking at the results, we need a cutoff to decide whether the split looks suspicious. For the main A/B test we will use 0.05, but for this SRM check we will use a stricter 0.01. This is because the SRM check is only a safety check, and a failed check can mean throwing away the whole experiment, so we want fewer false alarms. With 0.05, about 1 in 20 perfectly fair experiments would get flagged just by luck. Some companies go even stricter and use 0.001.

Let us decode the result of each of the above tests:

1. Binomial Test:

```
n_30 = (df['version'] == 'gate_30').sum()
n_total = len(df)

result = stats.binomtest(n_30, n_total, 0.5)
print(result.pvalue)
```
```
0.008692234389090966
```
If the game assigned players like a fair coin flip, we would expect about 45,094 in each group but we got 44,700 and 45,489. A binomial test gave p = 0.0087, meaning a gap this large would happen only about 1 time in 115 if the split were truly 50/50. That’s a mild warning sign, but the actual imbalance is under half a percentage point, so we treated it as a small caveat and continued with the analysis.

2. Chi-square goodness of fit:

```
counts = df['version'].value_counts()
chi2 , p = stats.chisquare(counts)
print(chi2, p)
```
```
6.9024049496058275 0.008607987810836262
``` 

The test measures how far these counts are from a perfect split, and gives a single number: a chi-square value of 6.90. A value of 0 would mean the groups are exactly equal, so the bigger the number, the bigger the gap. To judge whether 6.90 is large, we converted it into a p-value, which came out at 0.0086. This means a gap this big would appear only about 0.86% of the time if players were truly assigned 50/50. That’s below our 0.01 cutoff, so it was treated as a warning sign. At the stricter 0.001 cutoff it would have passed, which is why we call it a mild one. The actual imbalance is small (gate_30 got about 49.6% of players instead of 50%), so we continued with the analysis and noted it as a limitation.

3. One Proportion Z-Test:

```
stat_z, p_z = proportions_ztest(n_30, n_total, value=0.5, prop_var=0.5)
print(stat_z, p_z)
```
```
-2.627242841765063 0.00860798781083655
```
The one-proportion z-test asks a simple question: is gate_30’s share of players different from the 50% we planned? Gate_30 got 44,700 of 90,189 players, a share of 49.56%. The test measures how far this is from 50% in units of “normal wobble”, and gave a z-score of -2.63. In other words, the result sits about 2.6 wobbles below the middle. The minus sign only means gate_30 got slightly fewer players than expected. Converting this z-score into a p-value gives 0.0086, so a gap this large would appear only about 0.86% of the time if players were truly split 50/50. This matches the chi-square test exactly, because squaring the z-score (2.627² ≈ 6.90) gives the chi-square value. It’s the same test, written in a different form.

4. G-Test (Likelihood Ratio Test): 

```
counts = df["version"].value_counts()
g, p_g = stats.power_divergence(counts, lambda_="log-likelihood")
print(g, p_g)
```
```
6.9024929955475045 0.008607563904355658
```

The G-test is a close cousin of the chi-square test. Both compare the player counts we observed (44,700 and 45,489) with the counts we would expect from a perfect 50/50 split (45,094.5 each). The difference is in how they measure the gap. Chi-square adds up squared differences, while the G-test compares how likely the data is under a fair split against how likely it is under the best-fitting split. It gave G = 6.90 and p = 0.0086. With a sample this large, the two tests almost always agree, and here they match to four decimal places. We included it as another cross-check, and it points to the same mild imbalance.

5. Bayesian A/B Test (Beta - Binomial):

```
from scipy.special import betaln

k = n_30          # gate_30 players
n = n_total       # all players

# How likely is the data if the split is exactly 50/50?
log_m0 = n * np.log(0.5)

# How likely is the data if the true share could be anything from 0 to 1 (equally likely)?
log_m1 = betaln(k + 1, n - k + 1)

# Bayes factor: fair split vs "any split"
bf01 = np.exp(log_m0 - log_m1)
print("Bayes factor (fair split vs any split):", bf01)
```
```
Bayes factor (fair split vs any split): 7.597658491091126
```

```
rng = np.random.default_rng(42)
share = rng.beta(1 + k, 1 + n - k, 100000)

print("Mean share of gate_30:", share.mean())
print("95% credible interval:", np.percentile(share, [2.5, 97.5]))
print("P(share < 0.5):", (share < 0.5).mean())
```

```
Mean share of gate_30: 0.49563040455071544
95% credible interval: [0.49236937 0.49889611]
P(share < 0.5): 0.99579
```

The tests so far all ask whether the data would be surprising if the split were exactly 50/50. A Bayesian approach asks a different question: given the data, what is the most likely true share of players in gate_30, and how sure are we? We started with no strong belief, treating every share from 0% to 100% as equally likely. Then we updated that belief with the data (44,700 of 90,189 players in gate_30). This is the Beta-Binomial model: the Beta distribution describes my belief about the share, and the Binomial describes how the player counts arise.

The result is that gate_30’s share is about 49.56%, with a 95% credible interval of 49.24% to 49.89%. The probability that the true share is below 50% is 99.6%. So the split is very likely slightly under 50%, but only by 0.1 to 0.8 points. We also calculated a Bayes factor of 7.6, meaning the data is about 7.6 times more likely under an exact 50/50 split than under “any split is equally likely”. This leans towards a fair split, because the data landed very close to 50%. So the Bayesian results tell a slightly mixed story: the credible interval says the share is a little under 50%, while the Bayes factor mildly favours a fair split. The Bayes factor behaves this way because it compares exactly 50/50 against a very vague “any split” option, and a result this close to 50% is not penalised. Taken together, the tests suggest the split is slightly off, but by so little that we treat it as a mild flag and not a failure.

SRM check: all five tests side by side

![](supporting_images/SRM_table.png)

*The first four give almost the same p-value, and that is expected: they are four ways of looking at the same two counts, not four separate experiments. Squaring the z-score gives the chi-square value (2.63² ≈ 6.90), the G-test is a close cousin of chi-square, and the binomial test is the exact version of the same calculation. So they check each other’s arithmetic, they are not independent evidence. The p-value (0.0086) is below our 0.01 cutoff but would pass at 0.001, and the imbalance is under half a percentage point, so we treat it as a mild warning sign, continue the analysis and note it as a limitation.*


## Finding and Removing Outliers


Now the next step is to look for outliers in our data and to decide whether to keep or remove them.

```
plt.figure(figsize=(4,3))
sns.boxplot(x=df['sum_gamerounds'])
plt.title("Boxplot of game rounds")
plt.show()
```
![](python_images/with_outlier.png)

![](python_images/without_outlier.png)


- The box (middle 50% of players) is squeezed near 0 to about 50 rounds.

- The whisker ends around 120 rounds.
Everything beyond that is a long trail of dots. These are real players who played a lot. We won't remove them, they’re normal heavy users.

- The one truly suspicious point is the single player at ~49,854 rounds, which is far beyond even the heavy users (the next highest is under 3,000).

So we decided to remove it because 49,854 rounds in 14 days is about 3,500 rounds a day, which is roughly 2.5 rounds per minute, non-stop, for two weeks. No human does that. It’s most likely a bot, a test account, or a logging error. And removing it changes the mean and spread of game rounds, but barely affects retention, since it is only one player out of 90,189.

Now as we have removed outlier from our data let's see what my data looks like now.

```
df["sum_gamerounds"].describe()
```

count  ->  90188.000000

*[After removing that one outlier now we are left with data of 90188 players]*

mean   ->  51.345600

*[The average player of the game played 51 rounds]*

std    -> 102.735425

*[The players are very spread out as std is nearly double the mean]*

min    ->  0.000000

*[Some of the players downloaded the game but never played it]*

25%    -> 5.000000

*[25% of the players played 5 rounds or less]*

50%    -> 16.000000

*[Half of the players played up to the 16th round or less]*

75%    -> 51.000000

*[75% of the players played up to 51 rounds or less]*

max    -> 2961.000000

*[Some of the extreme players played up to 2961 rounds in 14 days]*


**Observations:**

1. Half of them play 16 rounds or fewer, and a quarter play 5 or fewer. Many players try the game and leave quickly.

2. The mean (51) is much bigger than the median (16). This is the sign of right-skewed data. A small group of heavy players pulls the average up, so the average doesn’t describe a typical player.

3. The 75% value is 51, which equals the mean. So about three quarters of players are below the average, which is another sign of the skew.

Comparing describe before and after removing outlier side by side:

```
BEFORE:
count    90189.000000
mean        51.897804
std        195.078537
min          0.000000
25%          5.000000
50%         16.000000
75%         51.000000
max      49854.000000

AFTER:
count    90188.000000
mean        51.345600
std        102.735425
min          0.000000
25%          5.000000
50%         16.000000
75%         51.000000
max       2961.000000
```


--> *After removing one implausible player (49,854 rounds), the mean dropped from 51.9 to 51.3 and the standard deviation nearly halved, while the quartiles stayed the same. Half of players play 16 rounds or fewer, but a few heavy players pull the average to 51, so the data is right-skewed.*


## The Business Problem, Hypotheses and Metrics


Till now we understood our data, from now onwards we will focus on understanding and solving the business problem.

Our *'Business Problem'* is:

**Does moving the first gate from level 30 to level 40 change player retention?**

**H0 (null)**: 7-day retention is the same for gate_30 and gate_40.

**H1 (alternative)**: 7-day retention is different between them.


***[A metric is just the number you use to judge whether the change worked.]***

Our *'Primary Metric'* is retention_7 

(Primary metric is 7-day retention because it shows long-term stickiness)

Our *'Secondary Metrics'* are retention_1 and sum_gamerounds

(Secondary metrics (1-day retention, game rounds) give extra context, i.e., was the retention after a day affected by the gate placement, or did the gate placement affect how much people played. They don’t decide the outcome but they do support the primary result)

Our chosen *'Significance Level'* is 0.05

(standard choice)

## Comparing Retention Between the Groups

```
# counts per group
summary = df.groupby("version").agg(
    players=("userid", "count"),
    retained_1=("retention_1", "sum"),
    retained_7=("retention_7", "sum"),
)

# rates in % (retained / total * 100)
summary["retention_1_%"] = (summary["retained_1"] / summary["players"] * 100).round(2)
summary["retention_7_%"] = (summary["retained_7"] / summary["players"] * 100).round(2)

summary
```
```
          players	 |retained_1   |retained_7	 |retention_1_%	  |retention_7_%
version					
gate_30 	44699	    20033	       8501	        44.82	         19.02
gate_40	    45489	    20119	       8279	        44.23	         18.20

```


1.1) 44.82% of the players stayed after day 1 when gate was at level 30.

1.2) 44.23% of the players stayed after day 1 when gate was at level 40.

2.1) 19.02% of the players stayed after day 7 when gate was at level 30.

2.2) 18.20% of the players stayed after day 7 when gate was at level 40.

Although just looking at the values of retained_1 it looks like more players were retained at gate_40, in actual the % values do not agree, because of our imbalanced split.

```
diff = summary.loc["gate_40", ["retention_1_%", "retention_7_%"]] - summary.loc["gate_30", ["retention_1_%", "retention_7_%"]]
print(diff.round(2))
```

```
retention_1_%   -0.59
retention_7_%   -0.82
```

The difference in retention between gate_30 and gate_40 is 0.59 points for day 1 and 0.82 points for day 7. The negative sign just shows that retention was higher at gate_30.

## Testing the Difference in Retention


Now it’s time for the retention test. For a problem like ours, “do two groups have different rates of a yes/no outcome?”, we have choices like:

1. z-test: We can use it here because it handles 2 groups perfectly.

2. Chi-square: We can use it but here it gives the same results as z-test because here we have only 2 groups to compare (gate_30/gate_40).

3. Fisher’s exact test: This test works best for small sample sets, as it does not use the bell-curve shortcut used by chi-square and z-test, which is not reliable for small counts. With big data sets like ours the shortcut is already accurate, so it adds nothing here.

4. Logistic regression: This works here comparatively the same as z-test but it brings more value as it can add more variables later on for comparison which we are initially not doing here but can be used for readers' own experimentation.

5. G-test: It works well for likelihood-based methods. For an A/B test like ours, there’s no real reason to prefer it.

6. Permutation test: It shuffles the group labels many times and checks how often a gap as big as ours appears by chance. It needs no formulas and no bell-curve assumption.
It answers “is there a difference?”, but not “how big is it?”. The bootstrap we will do next covers the size. For a simple retention rate, a formula already exists, so it adds nothing.

7. t-test: We choose it when the metric is a continuous number. Retention is a yes/no metric, so this test is not a good fit here.

So, we will be performing the 3 most relevant tests here:

1. z-test:

```
g7 = df.groupby("version")["retention_7"].agg(["sum", "count"])
stat, p = proportions_ztest(g7["sum"], g7["count"])
print(stat, p)

g1 = df.groupby("version")["retention_1"].agg(["sum", "count"])
stat1, p1 = proportions_ztest(g1["sum"], g1["count"])
print(stat1, p1)
```
```
Metric	                   z-score	p-value

7-day retention (primary)	3.16	0.0016

1-day retention (secondary)	1.78	0.075
```



-> p = 0.0016 means a gap this large would appear only about 0.16% of the time (about 1 in 630) if the gates were identical. The value is less than 0.05, therefore the difference is unlikely to be luck.

-> p = 0.075 > 0.05 means a gap like this would appear about 7.5% of the time (about 1 in 13) by luck, so we can’t claim a difference at day 1.

2. Chi-square:

```
from scipy.stats import chi2_contingency

table = pd.crosstab(df["version"], df["retention_7"])
chi2, p, dof, expected = chi2_contingency(table, correction=False)
print(chi2, p)
```

chi-square value: 9.96923845042939

p-value: 0.0015917731773992998

Here the chi-square value is the square of the z-score we saw above, i.e. 3.1574² = 9.969

The p-values are the same, because with 2 groups and a yes/no outcome the two tests are the same test written differently.

3. Logistic regression:

```
import statsmodels.formula.api as smf

df["ret7"] = df["retention_7"].astype(int)
model = smf.logit("ret7 ~ C(version)", data=df).fit()
print(model.summary())                      
```

![](python_images/logestic_regression.png)

In the above image:

-> z = −3.157: the same z-score as our z-test (3.157). The minus sign only reflects the direction (gate_40 minus gate_30).

-> P>|z| = 0.002: this is 0.0016 rounded, the same p-value again.

-> 95% interval [−0.088, −0.020]: in odds-ratio terms, 0.92 to 0.98. Both ends are below 1, so gate_40 is worse. If the interval included 1 (odds ratio of 1 means no effect), it wouldn’t be significant.

-> LLR p-value = 0.001592: a test of whether the model with the gate beats a model without it. It equals our chi-square p-value, 0.0015918.

-> Pseudo R-squared = 0.000115: this looks very small, but it just says that gate version explains very little of who comes back, since many other things drive retention. It doesn’t mean the model failed. The effect is real but small, and we already knew that.

Retention tests side by side (7-day retention):

![](supporting_images/retension_table.png)

All three give the same p-value, because for two groups and a yes/no outcome they are the same test written in different forms: the chi-square value is the z-score squared (3.157² ≈ 9.97), and the logistic regression z-score for the gate_40 effect matches the z-test, with the sign flipped because it measures gate_40 minus gate_30. The z-test is our main test, and the other two confirm the same result rather than adding independent evidence.

## How Big Is the Gap? Bootstrap Confidence Interval

We just learned from the p-value that the gap we see is unlikely to be luck and is probably real, but now we want to know how big this gap is and how sure we are about its size. We will be using bootstrap for this.


Just for an overview, the bootstrap works like this:

* We ran the experiment only once, so we have only one gap (-0.82 points). We can’t run it again, so we reuse our own data to imitate running it again.
* We make a new group of the same size from the gate_30 players, by picking players one at a time and putting each one back after picking (groups with replacement). In the new group some players appear more than once and some don’t appear at all. We do the same for gate_40. The rows are not just shuffled, the players are re-picked.
* We calculate retention_7 for each new group and the difference (gate_40 − gate_30).
* We repeat this 10,000 times, which gives 10,000 slightly different gaps.
* We sort them and cut off the lowest 2.5% and the highest 2.5%. What’s left is the 95% CI.

The spread of those 10,000 gaps shows how much the gap wobbles from sample to sample, which is exactly what a CI describes.

```
a = df[df["version"] == "gate_30"]["retention_7"].values
b = df[df["version"] == "gate_40"]["retention_7"].values
```

```
np.random.seed(42)          # makes results repeatable
n_boot = 10000
diffs = []

for _ in range(n_boot):
    sample_a = np.random.choice(a, size=len(a), replace=True)
    sample_b = np.random.choice(b, size=len(b), replace=True)
    diffs.append(sample_b.mean() - sample_a.mean())

diffs = np.array(diffs)
```
```
ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
print("Observed gap:", b.mean() - a.mean())
print("95% CI:", ci_low, ci_high)
print("Chance gate_40 is worse:", (diffs < 0).mean())
```
```
Observed gap: -0.00818318160884296
95% CI: -0.01315297814990258 -0.003155012335187616
Chance gate_40 is worse: 0.9985
```
Result interpretation:

-> Observed gap: -0.0082 = gate_40 has 0.82 points lower 7-day retention than gate_30. (Negative because we did gate_40 minus gate_30.)

-> 95% CI: -0.0132 to -0.0032 = the true gap is probably between 0.32 and 1.32 points lower for gate_40.

-> Chance gate_40 is worse: 0.9985 = in 99.85% of the 10,000 reshuffles, gate_40 came out lower. Only 15 times in 10,000 did it come out equal or better.


*What does this size mean? Gate_40 keeps about 0.8 fewer players out of every 100, and the true number is probably between 0.3 and 1.3. Compared with gate_30’s 19.02%, this is a relative drop of about 4.3% (probably between 1.7% and 6.9%). The gap is small but clearly in the same direction. Whether it is big enough to matter for the business depends on how much each retained player is worth, which we don’t have in this data.*


```
plt.figure(figsize=(8, 4))
plt.hist(diffs * 100, bins=50)
plt.axvline(0, color="red", linestyle="--", label="No difference")
plt.axvline(ci_low * 100, color="black")
plt.axvline(ci_high * 100, color="black")
plt.xlabel("Difference in 7-day retention (percentage points)")
plt.ylabel("Count")
plt.title("Bootstrap: gate_40 minus gate_30")
plt.legend()
plt.show()
```
![](python_images/bootstrap.png)

-> Each bar is how often a certain gap showed up across the 10,000 reshuffles.

-> The tall middle (around -0.8) is the most common gap, which is our observed one.

-> The two black lines mark the 95% range.

-> The red dashed line at 0 (no difference) sits outside that range. A few of the 10,000 reshuffles do reach past 0, but only about 15 of them, which is why we say gate_40 is worse because it came out lower in 99.85% of the reshuffles, not 100%.


## A Second View: Bayesian A/B Test

Let us look at the same result from another angle by performing a “Bayesian A/B Test”. The idea:

* We don’t know each gate’s true retention rate, so we start with no strong belief about it (every rate from 0% to 100% is equally likely). This is the 1 + in the code.
* We update that belief with the data (retained players and total players in each gate). The result is a Beta distribution for each gate: a spread of plausible true retention rates.
* We draw 100,000 plausible rates for each gate and subtract them, which gives 100,000 plausible gaps.
* From those gaps we read off the probability that gate_40 is worse, the middle 95% (the credible interval) and the average gap.

A credible interval means there is a 95% chance that the true gap lies in this range.

```
g7 = df.groupby("version")["retention_7"].agg(["sum", "count"])
s30, t30 = g7.loc["gate_30", "sum"], g7.loc["gate_30", "count"]
s40, t40 = g7.loc["gate_40", "sum"], g7.loc["gate_40", "count"]

rng = np.random.default_rng(42)
pa = rng.beta(1 + s30, 1 + t30 - s30, 100000)
pb = rng.beta(1 + s40, 1 + t40 - s40, 100000)
d = pb - pa

print("P(gate_40 worse):", (d < 0).mean())
print("95% credible interval (points):", np.percentile(d, [2.5, 97.5]) * 100)
print("Mean difference (points):", d.mean() * 100)
```
P(gate_40 worse): 0.99902

95% credible interval (points): [-1.32851328 -0.30998773]

Mean difference (points): -0.81978794690593

-> A Bayesian A/B test gave the same message as the bootstrap. There is a 99.9% probability that gate_40 has lower 7-day retention than gate_30. The best estimate of the drop is 0.82 percentage points, and there’s a 95% chance that the true drop lies between 0.31 and 1.33 points. Because the whole range is below zero, we are confident the direction is right, even though the exact size is uncertain.

![](supporting_images/b_b_test.png)

The two methods agree almost exactly, which is expected here because we have a lot of data and started with no strong belief. The 99.9% is about the direction (gate_40 is worse), not the size. The size is the small range of 0.31 to 1.33 points.

## Secondary Metric: Game Rounds (Mann-Whitney U Test)

All the above testing was done for the primary metric. Now we will move on to the secondary metric.

sum_gamerounds is a different kind of metric, so it needs a different test.

Till now retention was a yes/no case so we compared percentages (z-test). Game rounds is a number (3 rounds, 38 rounds, 165 rounds...), so we compare how much people played, not how many came back. It answers a new question: “Did the gate change how much people play, not just whether they return?”

The decision we have to make here is between t-test and Mann-Whitney U test.

A t-test compares averages. That works best when data is roughly bell-shaped, and heavy players can pull the average a lot. Ours is heavily skewed, therefore “Mann-Whitney U test” is the safer choice here.

It ignores the actual values and uses ranks:

1. Put all players from both groups in one list, sorted by rounds played.
2. Give each a rank (1 = fewest rounds, 90,188 = most).
3. Check whether one group’s players tend to have higher ranks than the other’s.

This compares ranks instead of averages, so a few very heavy players don’t dominate the result.

```
df.groupby("version")["sum_gamerounds"].agg(["count", "mean", "median", "max"])
```
```
	            count	 mean	   median	max
version				
gate_30	        44699	51.561869	16.0	2707
gate_40	        45489	51.133087	16.0	2961
```

```
x = df[df["version"] == "gate_30"]["sum_gamerounds"]
y = df[df["version"] == "gate_40"]["sum_gamerounds"]

stat, p = stats.mannwhitneyu(x, y, alternative="two-sided")
print(stat, p)
```
-> p = 0.2728: if both gates had the same game-round distribution, a gap like this would show up about 27.3% of the time. That’s not rare enough to call it real by our 0.05 cutoff.

-> U = 1,020,941,484.5: the rank score. It’s huge because it counts pairs of players: gate_30 × gate_40 = 44,699 × 45,489 ≈ 2,033,300,000 pairs. Half of that is about 1,016,656,000, which is what U would be if the groups were identical. Our U is about 0.4% above that halfway point, so gate_30 players rank slightly higher on rounds, but that small lean is well within what chance produces (p = 0.273).

Mean rounds were nearly identical (51.56 vs 51.13), and medians were the same (16 vs 16). Mann-Whitney gave p = 0.273. We found little evidence that gate position affects how much people play.

## Power Analysis


Next and the last section is "Power analysis".

Power analysis answers: how many players do we need to reliably detect a gap of a given size? Here “reliably” means an 80% chance of catching the gap at our 0.05 cutoff. Normally this is done before an experiment to plan the sample size. Here we use it afterwards, to see how small a gap our experiment could detect.

```
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

p1 = 0.1902   # gate_30 retention_7
p2 = 0.1820   # gate_40 retention_7

effect = proportion_effectsize(p1, p2)
n_needed = NormalIndPower().solve_power(
    effect_size=effect, power=0.8, alpha=0.05, ratio=1
)
print(effect, n_needed)
```

-> effect = 0.0211: a standardized measure of the gap between 19.02% and 18.20%. It’s very small (rough guide: 0.2 is “small”, 0.5 “medium”, 0.8 “large”). This one is a tenth of “small”, so it’s a tiny effect.

-> n_needed = 35,357: players needed per group to detect a gap this size.

We had about 45,000 per group, which is more than 35,357. This calculation uses the gap we already observed, so it only tells us the sample size needed for a gap this size, it does not prove the result by itself.

```
effect1 = proportion_effectsize(0.4482, 0.4423)
print(NormalIndPower().solve_power(effect_size=effect1, power=0.8, alpha=0.05, ratio=1))
```
```
111385.46854616719
```


To reliably detect a 0.59-point gap in 1-day retention, we would need about 111,400 players per group (about 223,000 total). We had 90,188 total, so an experiment this size could not reliably detect a gap that small. That’s why p = 0.075 can’t be read as “no difference”. The gap points the same way as day 7, but the result is inconclusive.


```
for gap in [0.002, 0.004, 0.006, 0.008, 0.010]:
    e = proportion_effectsize(0.1902, 0.1902 - gap)
    n = NormalIndPower().solve_power(effect_size=e, power=0.8, alpha=0.05, ratio=1)
    print(f"gap {gap*100:.1f} points -> {int(n):,} players per group")
```

```
gap 0.2 points -> 602,017 players per group
gap 0.4 points -> 149,890 players per group
gap 0.6 points -> 66,343 players per group
gap 0.8 points -> 37,162 players per group
gap 1.0 points -> 23,684 players per group
```

-> Halving the gap roughly quadruples the players. 0.8 → 0.4 goes from 37k to 150k. 0.4 → 0.2 goes from 150k to 602k.

-> Our 0.8-point row (37,162) is close to the 35,357 we got earlier. The small difference is because the earlier run used the exact observed gap (0.82), and this one uses a round 0.8.

-> With about 45,000 per group, this experiment could reliably detect gaps of about 0.7 points or more. A gap of 0.4 or smaller would likely slip through unnoticed.


## Conclusion

So, should the gate move from level 30 to level 40? Based on this experiment, no.

7-day retention, our primary metric, was 19.02% with gate_30 and 18.20% with gate_40. That is a drop of 0.82 points, and three different methods agree it is not luck: the z-test (p = 0.0016), the bootstrap (95% CI: 0.32 to 1.32 points) and the Bayesian test (99.9% chance that gate_40 is worse). The drop is small, but no metric in our data favoured gate_40: 1-day retention and game rounds showed no significant difference.

There are things we could not check. We have no revenue data, so we can’t tell whether a later gate earns more money per player, which is the real reason a company would try it. We only have 14 days of behaviour, and the split between the groups was slightly off (p = 0.0086), which we treated as a mild caveat. The next steps would be to measure revenue and to test a gate at a different level.

What this project taught us about A/B testing:

- Check the experiment before testing the idea: look for bad data, outliers and a fair split.

- Choose the primary metric and the cutoff before looking at the results.

- A p-value tells us whether a gap is real, but only the confidence interval tells us how big it is.

- Several tests on the same data agree with each other, but they are not extra evidence.

- “Not significant” does not mean “no effect”. It can also mean we don’t have enough evidence.

Data: synthetic, generated with the script at [https://github.com/MansiBramta/cookie-cats-synthetic-ab-test] to mirror the structure and summary statistics of the Cookie Cats A/B test. It contains no real player data.