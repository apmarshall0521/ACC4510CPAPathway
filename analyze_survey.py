import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load data
print("Loading data...")
df = pd.read_csv('Alternative CPA Pathways Survey_December 31, 2025_09.45.csv', header=0, skiprows=[1, 2])

# Filter for Graduate Students
df_grad = df[df['Q27'] == 'Graduate'].copy()
print(f"Total Graduate Students: {len(df_grad)}")

# Define Q31 Groups
df_grad['Awareness'] = df_grad['Q31'].apply(lambda x: 'Aware' if x == 'Yes' else 'Not Aware')

# Define Categories for ordering
likelihood_order = [
    'Extremely unlikely',
    'Somewhat unlikely',
    'Neither likely nor unlikely',
    'Somewhat likely',
    'Extremely likely'
]

satisfaction_order = [
    'Extremely dissatisfied',
    'Somewhat dissatisfied',
    'Neither satisfied nor dissatisfied',
    'Somewhat satisfied',
    'Extremely satisfied'
]

# Analysis function
def analyze_question(df, group_col, question_col, order):
    # Cross tabulate
    ct = pd.crosstab(df[group_col], df[question_col], normalize='index') * 100
    # Reindex to ensure all columns exist and are ordered
    ct = ct.reindex(columns=order, fill_value=0)
    # Ensure all groups exist
    ct = ct.reindex(['Aware', 'Not Aware'], fill_value=0)
    return ct

# Analyze Q35 (Likelihood)
print("\n--- Q35: Likelihood to pursue degree if known (Retrospective) ---")
q35_dist = analyze_question(df_grad, 'Awareness', 'Q35', likelihood_order)
print(q35_dist.round(1))

# Analyze Q37 (Satisfaction)
print("\n--- Q37: Satisfaction with current choice ---")
q37_dist = analyze_question(df_grad, 'Awareness', 'Q37', satisfaction_order)
print(q37_dist.round(1))

# Generate Grouped Bar Chart for Q35
print("\nGenerating Chart for Q35...")
ax = q35_dist.T.plot(kind='bar', figsize=(10, 6), width=0.8)

plt.title('Likelihood to Pursue Graduate Degree if Alternative Pathway Known\n(Q35 Response Distribution by Awareness Group)')
plt.ylabel('Percentage of Respondents (%)')
plt.xlabel('Likelihood')
plt.xticks(rotation=45, ha='right')
plt.legend(title='Awareness Before Starting')
plt.tight_layout()

# Save chart
chart_filename = 'q35_likelihood_chart.png'
plt.savefig(chart_filename)
print(f"Chart saved to {chart_filename}")

# Generate Summary Text
print("\n--- SUMMARY ---")
# Not Aware group analysis (Q35)
not_aware_unlikely = q35_dist.loc['Not Aware', ['Extremely unlikely', 'Somewhat unlikely']].sum()
not_aware_likely = q35_dist.loc['Not Aware', ['Extremely likely', 'Somewhat likely']].sum()

print(f"Among students who were NOT aware of the alternative pathway before starting (n={len(df_grad[df_grad['Awareness']=='Not Aware'])}):")
print(f" - {not_aware_unlikely:.1f}% said they would have been Unlikely to pursue the degree if they had known.")
print(f" - {not_aware_likely:.1f}% said they would have been Likely to pursue it anyway.")

if not_aware_unlikely > not_aware_likely:
    print(" -> Suggests a significant level of 'regret' or that the degree was pursued primarily for CPA eligibility which is now less restrictive.")
else:
    print(" -> Suggests the degree has value beyond just CPA eligibility for the majority.")

# Aware group analysis (Q37)
aware_dissatisfied = q37_dist.loc['Aware', ['Extremely dissatisfied', 'Somewhat dissatisfied']].sum()
aware_satisfied = q37_dist.loc['Aware', ['Extremely satisfied', 'Somewhat satisfied']].sum()

print(f"\nAmong students who WERE aware of the alternative pathway before starting (n={len(df_grad[df_grad['Awareness']=='Aware'])}):")
print(f" - {aware_satisfied:.1f}% are Satisfied with their choice.")
print(f" - {aware_dissatisfied:.1f}% are Dissatisfied.")

if aware_satisfied > aware_dissatisfied:
    print(" -> Suggests that those who made an informed choice are generally happy with it.")
else:
    print(" -> Suggests dissatisfaction even among those who knew.")

print("\n--- Conclusion ---")
if not_aware_unlikely > 20: # Arbitrary threshold for "significant" regret
    print("Early knowledge is crucial. A substantial portion of students who didn't know about the alternative pathway indicate they might not have enrolled if they had known. This suggests that for these students, the graduate degree was seen primarily as a means to CPA eligibility, which the alternative pathway now provides more efficiently.")
else:
    print("Early knowledge seems less critical for enrollment decisions, as most students would have pursued the degree regardless.")

if aware_satisfied > 80:
     print("Furthermore, students who did know and chose to enroll are highly satisfied, reinforcing the intrinsic value of the program for informed students.")
