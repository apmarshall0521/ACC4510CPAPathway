import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load data
print("Loading data...")
try:
    df = pd.read_csv('Alternative CPA Pathways Survey_December 31, 2025_09.45.csv', header=0, skiprows=[1, 2])
except FileNotFoundError:
    print("Error: CSV file not found.")
    exit(1)

# =============================================================================
# PART A: Curriculum Priorities (Q8)
# =============================================================================
print("\n--- Part A: Curriculum Priorities ---")

# Define mapping for Q8 columns
q8_cols = ['Q8_1', 'Q8_2', 'Q8_3', 'Q8_4', 'Q8_5', 'Q8_6', 'Q8_7']
q8_labels = [
    'Auditing',
    'Taxation',
    'Financial Accounting',
    'Management Accounting',
    'Information Systems',
    'Data Analytics',
    'Other Business'
]
q8_map = dict(zip(q8_cols, q8_labels))

# Filter relevant columns and ensure numeric
df_q8 = df[q8_cols + ['Q46']].copy()

for col in q8_cols:
    df_q8[col] = pd.to_numeric(df_q8[col], errors='coerce')

# Segment by Q46 (Working > 20 hours)
# Yes = Working, No/NaN = Not Working (or not > 20 hours)
df_q8['Working_Acc'] = df_q8['Q46'].apply(lambda x: 'Working' if x == 'Yes' else 'Not Working')

# Calculate mean rank per group
# Note: Lower rank means higher priority (1st, 2nd, etc.)
mean_ranks = df_q8.groupby('Working_Acc')[q8_cols].mean().T
mean_ranks.index = mean_ranks.index.map(q8_map)

# Sort by overall mean rank (or by one of the groups)
# Let's sort by 'Working' group for better visualization
mean_ranks = mean_ranks.sort_values(by='Working')

print("Average Rankings by Group (Lower is Better):")
print(mean_ranks.round(2))

# Generate Horizontal Bar Chart
print("\nGenerating Chart for Q8...")
# Plot
ax = mean_ranks.plot(kind='barh', figsize=(10, 6), width=0.8)

plt.title('Average Curriculum Subject Rankings\n(Lower Rank = Higher Priority)')
plt.xlabel('Average Rank')
plt.ylabel('Subject')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()

chart_filename = 'q8_curriculum_ranking.png'
plt.savefig(chart_filename)
print(f"Chart saved to {chart_filename}")


# =============================================================================
# PART B: The 'Unreplaceable' Value (Q24)
# =============================================================================
print("\n--- Part B: The 'Unreplaceable' Value ---")

# Define mapping for Q24 columns
q24_cols = ['Q24_1', 'Q24_2', 'Q24_3', 'Q24_4', 'Q24_5', 'Q24_6']
q24_labels = [
    'CPA Exam Prep',
    'Networking',
    'Faculty Interaction',
    'Technical Skills',
    'Soft Skills',
    'Internship'
]
q24_map = dict(zip(q24_cols, q24_labels))

df_q24 = df[q24_cols].copy()

for col in q24_cols:
    df_q24[col] = pd.to_numeric(df_q24[col], errors='coerce')

# Calculate frequency of #1 Rank (Hardest to Replace)
top_rank_counts = {}
for col in q24_cols:
    count = (df_q24[col] == 1).sum()
    top_rank_counts[q24_labels[q24_cols.index(col)]] = count

total_responses = df_q24.dropna(how='all').shape[0] # Count valid rows
top_rank_pct = {k: (v / total_responses) * 100 for k, v in top_rank_counts.items()}

# Find the most frequent #1 choice
sorted_top_rank = sorted(top_rank_pct.items(), key=lambda item: item[1], reverse=True)
most_unreplaceable = sorted_top_rank[0]

print("Percentage of respondents ranking as #1 (Hardest to Replace):")
for item in sorted_top_rank:
    print(f"- {item[0]}: {item[1]:.1f}%")

# Calculate Mean Rank for Classroom vs On-Job interpretation
# Lower Mean = Harder to Replace -> Classroom
# Higher Mean = Easier to Replace -> On Job
mean_ranks_q24 = df_q24.mean()
mean_ranks_q24.index = mean_ranks_q24.index.map(q24_map)
mean_ranks_q24 = mean_ranks_q24.sort_values()

print("\nAverage Rank (Lower = Harder to Replace = Classroom):")
print(mean_ranks_q24.round(2))


# =============================================================================
# PART C: Interest in Micro-credentials (Q25 & Q23)
# =============================================================================
print("\n--- Part C: Interest in Micro-credentials ---")

df_q25 = df[['Q25', 'Q23']].dropna().copy()

# Map Q25 to numeric
q25_mapping = {
    'Very attractive': 5,
    'Somewhat attractive': 4,
    'Neither attractive nor unattractive': 3,
    'Somewhat unattractive': 2,
    'Not at all attractive': 1
}
df_q25['Attractiveness'] = df_q25['Q25'].map(q25_mapping)

# Clean Q23 (Years of Experience)
# Check for non-numeric values and force convert
df_q25['Years_Exp'] = pd.to_numeric(df_q25['Q23'], errors='coerce')
df_q25 = df_q25.dropna(subset=['Years_Exp', 'Attractiveness'])

# Bin Years of Experience for better grouping if many unique values
# Check distribution first
# If values are small integers, we can group directly or make small bins.
# Let's create bins: 0-1, 2-4, 5+
bins = [-1, 1, 4, 100]
labels = ['0-1 Years', '2-4 Years', '5+ Years']
df_q25['Exp_Group'] = pd.cut(df_q25['Years_Exp'], bins=bins, labels=labels)

# Calculate mean attractiveness per group
mean_attractiveness = df_q25.groupby('Exp_Group', observed=False)['Attractiveness'].mean()
count_per_group = df_q25['Exp_Group'].value_counts()

print("Attractiveness of Graduate Certificate by Work Experience (1-5 Scale):")
for group in labels:
    if group in mean_attractiveness.index:
        print(f"- {group} (n={count_per_group[group]}): {mean_attractiveness[group]:.2f}")
    else:
        print(f"- {group}: No Data")


# =============================================================================
# OUTPUT SUMMARY
# =============================================================================

summary_lines = []
summary_lines.append("Analysis Summary")
summary_lines.append("================")
summary_lines.append("")

# Part A Summary
summary_lines.append("Part A: Curriculum Priorities (Q8)")
summary_lines.append("----------------------------------")
summary_lines.append("Comparison of Top-Ranked Subjects (Working vs Not Working):")
# Get top 3 for each
top3_working = mean_ranks.sort_values(by='Working').head(3).index.tolist()
top3_not_working = mean_ranks.sort_values(by='Not Working').head(3).index.tolist()

summary_lines.append(f"Top 3 Priorities for Working Students: {', '.join(top3_working)}")
summary_lines.append(f"Top 3 Priorities for Non-Working Students: {', '.join(top3_not_working)}")
summary_lines.append("")
summary_lines.append("Average Rankings Table (Lower = Higher Priority):")
summary_lines.append(mean_ranks.round(2).to_string())
summary_lines.append("")

# Part B Summary
summary_lines.append("Part B: The 'Unreplaceable' Value (Q24)")
summary_lines.append("---------------------------------------")
summary_lines.append(f"Most Frequently Ranked #1 (Hardest to Replace): {most_unreplaceable[0]} ({most_unreplaceable[1]:.1f}%)")
summary_lines.append("")
summary_lines.append("Classroom vs. On-the-Job Learning Interpretation:")
summary_lines.append("(Based on Q24: Harder to replace by work experience = Better taught in Classroom)")
summary_lines.append("")
summary_lines.append("Skills Most Effectively Taught in Classroom (Hardest to Replace):")
for item in mean_ranks_q24.head(3).items():
    summary_lines.append(f"- {item[0]} (Avg Rank: {item[1]:.2f})")

summary_lines.append("")
summary_lines.append("Skills Best Learned On the Job (Easiest to Replace):")
for item in mean_ranks_q24.tail(3).sort_values(ascending=False).items():
    summary_lines.append(f"- {item[0]} (Avg Rank: {item[1]:.2f})")

summary_lines.append("")

# Part C Summary
summary_lines.append("Part C: Interest in Micro-credentials (Q25)")
summary_lines.append("-------------------------------------------")
summary_lines.append("Attractiveness of Graduate Certificate by Years of Work Experience (1-5 Scale):")
for group in labels:
    if group in mean_attractiveness.index:
        val = mean_attractiveness[group]
        summary_lines.append(f"- {group}: {val:.2f}")

# Interpretation
# Compare 5+ years vs 0-1 years
val_low = mean_attractiveness.get('0-1 Years', np.nan)
val_high = mean_attractiveness.get('5+ Years', np.nan)

summary_lines.append("")
summary_lines.append("Interpretation:")
if pd.isna(val_low) or pd.isna(val_high):
    summary_lines.append("-> Insufficient data to compare experience levels.")
elif val_high > val_low:
    summary_lines.append("-> Professionals with MORE experience are MORE interested in certificates than those with less experience.")
else:
    summary_lines.append("-> Professionals with MORE experience are LESS (or EQUALLY) interested in certificates than those with less experience.")

with open('curriculum_analysis_summary.txt', 'w') as f:
    f.write('\n'.join(summary_lines))

print("\nSummary saved to curriculum_analysis_summary.txt")
