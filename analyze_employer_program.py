import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1. Data Preparation
print("Loading data...")
try:
    df = pd.read_csv('Alternative CPA Pathways Survey_December 31, 2025_09.45.csv', header=0, skiprows=[1, 2])
except FileNotFoundError:
    print("Error: CSV file not found.")
    exit(1)

# 2. Analysis Part A: Employer Pressure vs. Pathway Perception

print("\n--- Part A: Employer Pressure vs. Pathway Perception ---")

# Filter for relevant columns and drop NaNs
df_part_a = df[['Q49', 'Q6']].dropna()

# Define order for Perception
perception_order = [
    'Very Negative',
    'Somewhat Negative',
    'Neutral',
    'Somewhat Positive',
    'Very Positive'
]

# Group by Q49 and calculate distribution
# normalize='index' gives percentages per group (Yes/No)
perception_dist = pd.crosstab(df_part_a['Q49'], df_part_a['Q6'], normalize='index') * 100

# Reindex to ensure correct column order
perception_dist = perception_dist.reindex(columns=perception_order, fill_value=0)

print("Distribution of Perception (Q6) by Employer Requirement (Q49):")
print(perception_dist.round(1))

# Visualization for Part A
print("\nGenerating Chart for Part A...")
ax = perception_dist.plot(kind='bar', stacked=True, figsize=(10, 6), colormap='RdYlGn')

plt.title('Perception of Alternative CPA Pathway by Employer Degree Requirement')
plt.ylabel('Percentage of Respondents (%)')
plt.xlabel('Employer Requires/Encourages Graduate Degree (Q49)')
plt.legend(title='Perception (Q6)', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()

chart_filename = 'q6_perception_by_employer_pressure.png'
plt.savefig(chart_filename)
print(f"Chart saved to {chart_filename}")


# 3. Analysis Part B: Program Format vs. Valued Qualities

print("\n--- Part B: Program Format vs. Valued Qualities ---")

# Filter for relevant columns and drop NaNs in Q57
# We keep NaNs in Q39 columns for now, the mean calculation will handle them (skipna=True by default)
df_part_b = df[['Q57', 'Q39_1', 'Q39_2']].dropna(subset=['Q57'])

# Mapping for Importance
importance_map = {
    'Extremely important': 5,
    'Very important': 4,
    'Moderately important': 3,
    'Slightly important': 2,
    'Not at all important': 1
}

# Apply mapping
df_part_b['Q39_1_Score'] = df_part_b['Q39_1'].map(importance_map)
df_part_b['Q39_2_Score'] = df_part_b['Q39_2'].map(importance_map)

# Group by Q57 and calculate mean
# Q39_1: CPA Exam Prep
# Q39_2: Networking Opportunities
# Using numeric_only=True to avoid errors if mapping failed for some reason (though we mapped to new cols)
avg_scores = df_part_b.groupby('Q57')[['Q39_1_Score', 'Q39_2_Score']].mean()

print("Average Importance Scores by Program Format (Q57):")
print(avg_scores.round(2))


# 4. Summary Output

summary_lines = []
summary_lines.append("Analysis Summary")
summary_lines.append("================")
summary_lines.append("")

summary_lines.append("Part A: Employer Pressure vs. Pathway Perception")
summary_lines.append("------------------------------------------------")
summary_lines.append("Distribution of Perception (Q6) by Employer Requirement (Q49):")
summary_lines.append(perception_dist.round(1).to_string())
summary_lines.append("")

# Interpret Part A
yes_positive = perception_dist.loc['Yes', ['Very Positive', 'Somewhat Positive']].sum() if 'Yes' in perception_dist.index else 0
no_positive = perception_dist.loc['No', ['Very Positive', 'Somewhat Positive']].sum() if 'No' in perception_dist.index else 0
yes_negative = perception_dist.loc['Yes', ['Very Negative', 'Somewhat Negative']].sum() if 'Yes' in perception_dist.index else 0
no_negative = perception_dist.loc['No', ['Very Negative', 'Somewhat Negative']].sum() if 'No' in perception_dist.index else 0

summary_lines.append("Interpretation:")
summary_lines.append(f"- Students whose employers REQUIRE/ENCOURAGE a graduate degree (Yes): {yes_positive:.1f}% Positive, {yes_negative:.1f}% Negative.")
summary_lines.append(f"- Students whose employers DO NOT require it (No): {no_positive:.1f}% Positive, {no_negative:.1f}% Negative.")

if yes_positive > no_positive:
    summary_lines.append("-> Students under employer pressure have a MORE POSITIVE view of the alternative pathway.")
    summary_lines.append("   This might seem counter-intuitive if they are 'forced' to do the degree, but perhaps they see the alternative as a relief they wish they had.")
elif yes_positive < no_positive:
    summary_lines.append("-> Students under employer pressure have a LESS POSITIVE view of the alternative pathway.")
    summary_lines.append("   This suggests they might value the traditional path more or are justifying their current effort.")
else:
    summary_lines.append("-> Employer pressure does not seem to significantly differentiate perception.")

summary_lines.append("")
summary_lines.append("Part B: Program Format vs. Valued Qualities")
summary_lines.append("-------------------------------------------")
summary_lines.append("Average Importance Scores (1-5 scale):")
summary_lines.append(avg_scores.round(2).to_string())
summary_lines.append("")

# Interpret Part B
# Check mapping logic
# Online
online_prep = avg_scores.loc['Fully or mostly online', 'Q39_1_Score'] if 'Fully or mostly online' in avg_scores.index else np.nan
online_net = avg_scores.loc['Fully or mostly online', 'Q39_2_Score'] if 'Fully or mostly online' in avg_scores.index else np.nan
# In Person
person_prep = avg_scores.loc['Fully or mostly in person', 'Q39_1_Score'] if 'Fully or mostly in person' in avg_scores.index else np.nan
person_net = avg_scores.loc['Fully or mostly in person', 'Q39_2_Score'] if 'Fully or mostly in person' in avg_scores.index else np.nan

summary_lines.append("Interpretation:")
summary_lines.append(f"- Online Students: Exam Prep = {online_prep:.2f}, Networking = {online_net:.2f}")
summary_lines.append(f"- In-Person Students: Exam Prep = {person_prep:.2f}, Networking = {person_net:.2f}")

# Helper for comparison with NaN
def compare_scores(score1, score2, label1, label2, metric_name):
    if pd.isna(score1) or pd.isna(score2):
        return f"-> Cannot compare {metric_name} between {label1} and {label2} due to missing data (NaN)."
    elif score1 > score2:
        return f"-> {label1} prioritize {metric_name} MORE than {label2}."
    else:
        return f"-> {label1} prioritize {metric_name} LESS or EQUALLY to {label2}."

summary_lines.append(compare_scores(online_prep, person_prep, "Online students", "In-Person students", "CPA Exam Prep (Utility)"))
summary_lines.append(compare_scores(person_net, online_net, "In-Person students", "Online students", "Networking (Social Capital)"))

# Comparison within groups
if not pd.isna(online_prep) and not pd.isna(online_net):
    if online_prep > online_net:
        summary_lines.append("-> Online students prioritize Exam Prep over Networking.")
    else:
        summary_lines.append("-> Online students prioritize Networking over Exam Prep.")
else:
    summary_lines.append("-> Cannot compare preferences within Online students due to missing data.")

if not pd.isna(person_prep) and not pd.isna(person_net):
    if person_net > person_prep:
        summary_lines.append("-> In-Person students prioritize Networking over Exam Prep.")
    else:
        summary_lines.append("-> In-Person students prioritize Exam Prep over Networking (or equal).")
else:
    summary_lines.append("-> Cannot compare preferences within In-Person students due to missing data.")

if df['Q57'].value_counts().get('Fully or mostly in person', 0) < 5:
    summary_lines.append("\nNOTE: Very small sample size for In-Person students. Comparisons may not be statistically significant.")

# Write summary to file
with open('analysis_summary.txt', 'w') as f:
    f.write('\n'.join(summary_lines))

print("\nSummary saved to analysis_summary.txt")
