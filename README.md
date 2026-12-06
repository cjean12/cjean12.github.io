# Predicting NYC Rodent Service Complaints
Collaborators: Moataz Abdelaziz, Joseph Louis, Cyndie Jean, and Autumn Salcedo

# Introduction

We are using the NYC 311 Service Request dataset from NYC Open Data. We will focus on rodent complaints from 2021-2025. We choose this topic for numerous reasons. First, the dataset is quite large and it deals with real-life problems. With a dataset this large, it will require us to do some data processing and cleaning. That will be discussed in further details in the next section. The second reason we choose to work with data from New York City (NYC) specifically is because as a group, we all had similar experiences of seeing rodents across NYC. Rodents are something that is common in NYC, and it is even synonymous when people think of a big city like NYC.

With this dataset, our main goal is to analyze temporal and spatial patterns of rodent complaints. We will also explore whether historical data can make future predictions regarding rodent complaint trends. We will touch on the following questions:
- How do the number of rodent complaints per day differ between weekdays and weekends?
- Does the number of daily complaints vary by NYC borough?
- Is there any relationship between today's and yesterday's rodent complaint count?
- To what extent can we use previous rodent complaint counts to predict the count for what comes next day?
  
Understanding these patterns/relationships will help us pinpoint time and places with high quantities of complaints.

# Data Preprocessing and Data Cleaning
For our dataset, we will be using data from [NYC Open Data](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9/about_data). We will go to the Data tab, and then click on the Action drop-down to choose query data. It will bring us to a page where we can filter the dataset. We will add the following filters:
- Created Date is between January 1, 2021 and December 31,2025
- Problem (formerly Complaint Type) is Rodent

Once those filters have been applied, you can go ahead and click export. Once the file is downloaded as a CSV, you can save it as "queryed_dataset.csv"
 
  **Imports** 
```python    
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import seaborn as sns
from scipy.stats import ttest_ind, f_oneway, pearsonr
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
```    
Once we have loaded our dataset to our python notebook we will rename and tidy up some of the columns with the following codes:
```python
df = df.rename(columns={
    "Problem (formerly Complaint Type)": "Complaint Type",
    "Problem Detail (formerly Descriptor)": "Descriptor",
})
df.columns = (df.columns.str.strip().str.lower()
              .str.replace(r"[^\w]+", "_", regex=True).str.strip("_"))
```

```python
print(df.shape, df.columns.tolist())
```

```python
date_fmt = "%m/%d/%Y %I:%M:%S %p"
for col in ["created_date", "closed_date", "resolution_action_updated_date"]:
    df[col] = pd.to_datetime(df[col], format=date_fmt, errors="coerce")
```
```python
# Extracting time features into multiple columns
df["year"]        = df["created_date"].dt.year
df["month"]       = df["created_date"].dt.month
df["year_month"]  = df["created_date"].dt.to_period("M")
df["day_of_week"] = df["created_date"].dt.day_name()
df["hour"]        = df["created_date"].dt.hour
df["season"] = df["month"].map({12: "Winter", 1: "Winter", 2: "Winter",
                                3: "Spring", 4: "Spring", 5: "Spring",
                                6: "Summer", 7: "Summer", 8: "Summer",
                                9: "Fall", 10: "Fall", 11: "Fall"})
```

```python
# New feature: days it took to resolve a rodent complaint
df["resolution_days"] = (df["closed_date"] - df["created_date"]).dt.total_seconds() / 86400
```

```python
# Text-to-number conversions
for col in ["x_coordinate_state_plane", "y_coordinate_state_plane"]:   # "1,024,887" -> 1024887
    df[col] = pd.to_numeric(df[col].str.replace(",", ""), errors="coerce").astype("Int64")
df["police_precinct"] = df["police_precinct"].str.extract(r"(\d+)")[0].astype("Int64")  # "Precinct 112" -> 112
df["council_district"] = df["council_district"].astype("Int64")       # 29.0 -> 29 (nullable int)
df["community_board_num"] = df["community_board"].str.extract(r"^(\d+)")[0].astype("Int64")  # "06 QUEENS" -> 6
df["unique_key"] = df["unique_key"].astype(str)                       # an ID, not a quantity
```

```python
# Feature extraction: turn the long resolution sentences into short outcome labels
def outcome(text):
    if pd.isna(text):
        return "No resolution recorded"
    t = text.lower()
    if "earlier complaint" in t:               return "Duplicate"
    if "minor violations" in t:                return "Passed (minor violations)"
    if "found violations" in t or "violations were identified" in t:
                                               return "Violations found"
    if "did not find any violations" in t:     return "Passed"
    if "could not access" in t or "unsafe" in t: return "No access"
    if "referred it to another agency" in t:   return "Referred"
    if "could not locate" in t:                return "Address not found"
    return "Other"

df["inspection_outcome"] = df["resolution_description"].map(outcome)
```
```python
# Convert repeated text values to the category type (to save  memory, and have faster groupby processing)
cat_cols = ["descriptor", "additional_details", "location_type", "address_type", "city",
            "status", "borough", "open_data_channel_type", "day_of_week", "season",
            "inspection_outcome"]
for col in cat_cols:
    df[col] = df[col].astype("category")

print("Number of Complaints and Columns")
print(df.shape)
print(df.dtypes.to_string())
```
After we have parsed and transformed the data, we can now organize the data a bit.

```python
df.info()
df = df.dropna(axis = 1, how = 'all') #drops all the columns with empty values.
df.columns
```
```python
# Creating Lists of Column types
time_columns = ['created_date', 'closed_date', 'year', 'month', 'year_month',
                'day_of_week', 'hour', 'resolution_days',
                'season', 'resolution_action_updated_date']
complaint_columns = ['agency', 'agency_name', 'complaint_type','descriptor',
                     'additional_details', 'status', 'resolution_description',
                     'community_board', 'open_data_channel_type', 'inspection_outcome']
location_columns = ['location_type', 'incident_zip', 'incident_address', 'street_name',
                    'cross_street_1', 'cross_street_2', 'intersection_street_1',
                    'intersection_street_2', 'address_type', 'city', 'landmark',
                    'council_district', 'police_precinct', 'borough',
                    'x_coordinate_state_plane', 'y_coordinate_state_plane', 'location',
                    'park_facility_name', 'park_borough', 'latitude', 'longitude',
                    'community_board_num']
# Changing month_year into a string to become compatible with SQL
df['year_month'] = df['year_month'].astype(str)
```
After we have organized the data a bit, we can now start to clean the data. We are going to look for duplicates and missing values, and properly handle them.
```python
# Check for duplicates
print("Number of duplicates:", df.duplicated().sum())
print("Duplicate unique keys:", df["unique_key"].duplicated().sum())
```

```python
# Missing Values in Dataset
df.isnull().sum().sort_values(ascending=False)
```
```python
# Drop additional_details as most of its values are missing
df = df.drop(columns=["additional_details"])
```
```python
df.loc[df["closed_date"].isna(), "status"].value_counts(dropna=False)
# Missing closed dates are still in progress so will keep them
```
```python
df.loc[(df["closed_date"].isna())&(df["status"]=="Unspecified"),["unique_key", "created_date", "status", "resolution_description"]]
# 2 complaints only have unspecified status without resolution information, will keep them as the complaint records are still valid
```
```python
df.loc[df["resolution_description"].isna(),"status"].value_counts(dropna=False)
# inspection_outcome feature labels these as "No resolution recorded"
```
```python
print("Missing landmark:",round(df["landmark"].isna().mean()*100,3))
# Landmark is missing 4.452% of records
```
```python
print("Missing BBL %:",round(df["bbl"].isna().mean()*100,3))
# BBL is missing 3.499% of records, not every complaint has it
```
```python
cols = ["latitude", "longitude", "location","x_coordinate_state_plane", "y_coordinate_state_plane"]

(df[cols].isna().mean()*100).round(3)
# Geographic coordinates are missing in only 0.64% of records
```
```python
cols = ["city", "council_district", "community_board_num", "police_precinct", "borough", "incident_zip"]

(df[cols].isna().mean()*100).round(2)
```
```python
for col in ["borough", "status", "descriptor", "open_data_channel_type"]:
    print(df[col].value_counts(dropna=False))
```
```python
# Replace 2 missing borough values with "Unspecified" category
df["borough"] = df["borough"].fillna("Unspecified")
```
```python
print("Invalid resolution days:", (df["resolution_days"]<0).sum())
df["resolution_days"].describe()
```
```python
df.loc[df["resolution_days"]<0,["unique_key", "created_date", "closed_date", "status", "resolution_days"]]
```
```python
# Fix complaint dates where closed_date is earlier than created_date
invalid_dates = df["closed_date"] < df["created_date"]
df.loc[invalid_dates, "closed_date"] = pd.NaT
df.loc[invalid_dates, "resolution_days"] = pd.NA

print("Dates fixed:",invalid_dates.sum())
```
```python
df.isnull().sum().sort_values(ascending=False)
# closed_date,resolution_days are complaints in progress
# resolution_description when no resolution was recorded
# landmark,bbl,city,coordinates are not there for all complaint
# small missing counts in zip,community board and the rest are not worth deleting valid complaints for
```
```python
#Final Check
print("Final shape:", df.shape)
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate unique keys:", df["unique_key"].duplicated().sum())
print("Negative resolution days:", (df["resolution_days"]<0).sum())
print("Missing created dates:", df["created_date"].isna().sum())
print(df["complaint_type"].value_counts())
```
# Data Exploration and Summary Statistics

```python
# Check correlations between numerical features
check_features = ['year', 'month', 'hour', 'resolution_days', 'latitude', 'longitude', 'x_coordinate_state_plane', 'y_coordinate_state_plane']

df[check_features].corr().round(3)
```
```python
#Dataset overview
print("Date range:", df["created_date"].min(), "to", df["created_date"].max())
print("Rodent complaint types:")
print(df["descriptor"].value_counts())
print("\nComplaints by borough:")
print(df["borough"].value_counts())
```
# Hypothesis Test 1: Weekdays v Weekends
```python
# convert individual complaint rows into daily complaint counts
# Create daily complaint counts
daily_counts = (df.groupby(df["created_date"].dt.date).size().reset_index(name="complaint_count"))

daily_counts["created_date"] = pd.to_datetime(daily_counts["created_date"])

# Classify each day as Weekday or Weekend
daily_counts["day_type"] = daily_counts["created_date"].dt.dayofweek.apply(lambda x: "Weekend" if x >= 5 else "Weekday")

print(daily_counts.head())
print("\nNumber of days:", len(daily_counts))
print("\nSummary by day type:")
print(daily_counts.groupby("day_type")["complaint_count"].describe())
```
```python
# Welch’s t-test to see if weekday and weekend means are significantly different (2 groups have different sample sizes,standard deviations)
weekday_counts = daily_counts.loc[daily_counts["day_type"] == "Weekday", "complaint_count"]
weekend_counts = daily_counts.loc[daily_counts["day_type"] == "Weekend", "complaint_count"]

t_stat, p_value = ttest_ind(weekday_counts, weekend_counts, equal_var=False)
print("T-statistic:", round(t_stat, 3))
print("P-value:", p_value)
```
```python
plt.figure(figsize=(7, 5))

plt.boxplot([weekday_counts, weekend_counts],tick_labels=["Weekday", "Weekend"], patch_artist=True, boxprops={"facecolor": "teal", "alpha": 0.4}, medianprops={"color": "darkorange", "linewidth":2}
, flierprops={"markersize": 4, "alpha": 0.4})
plt.title("Daily NYC Rodent Complaints: Weekdays vs Weekends", fontsize=14, fontweight="bold", pad=12)
plt.tight_layout()
plt.ylabel("Daily Complaint Count")
plt.xlabel("Day Type")
ax = plt.gca()
ax.set_facecolor("#F8FAFC")
ax.set_axisbelow(True)
ax.grid(linestyle="--", alpha=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.show()
```
# Hypothesis Test 2: ANOVA Borough Comparisons
```python
borough_list = ["BROOKLYN","MANHATTAN","QUEENS", "BRONX", "STATEN ISLAND"]

# Counting complains using complete dates
borough_counts = pd.crosstab(
    df["created_date"].dt.normalize(),
    df["borough"])

# Include days with zero complaints
borough_counts = borough_counts.reindex(index=pd.date_range("2021-01-01", "2025-12-31"), columns=borough_list, fill_value=0)

borough_daily = (borough_counts.rename_axis("created_date").reset_index().melt(id_vars=["created_date"], var_name="borough", value_name="complaint_count"))
borough_daily.groupby("borough")["complaint_count"].describe()
```
```python
groups = [borough_daily.loc[borough_daily["borough"] == borough,"complaint_count"]
    for borough in ["BROOKLYN","MANHATTAN","QUEENS", "BRONX", "STATEN ISLAND"]]

f_stat, p_value = f_oneway(*groups)

print("F-statistic:", round(f_stat,3))
print("P-value:", "< 0.001" if p_value < 0.001 else p_value)
```
```python
plt.figure(figsize=(9, 5))
boroughs = ["BROOKLYN","MANHATTAN","QUEENS", "BRONX", "STATEN ISLAND"]

data = [borough_daily.loc[borough_daily["borough"] == borough, "complaint_count"] for borough in boroughs]

plt.boxplot(data, tick_labels=boroughs)

plt.title("Daily Rodent Complaints by NYC Borough", fontsize=14, fontweight="bold", pad=12)
plt.tight_layout()
plt.xlabel("Borough")
plt.ylabel("Daily Complaint Count")
ax = plt.gca()
ax.set_facecolor("#F8FAFC")
ax.set_axisbelow(True)
ax.grid(linestyle="--", alpha=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.show()
```
# Hypothesis Test 3: Correlation Today v Yesterday
```python
# Previous day's complaint count
daily_counts["yesterday_count"] = daily_counts["complaint_count"].shift(1)
correlation_data = daily_counts.dropna(subset=["complaint_count", "yesterday_count"])
correlation_data[["complaint_count", "yesterday_count"]].head()
```
```python
# Pearson correlation
value, corr_p = pearsonr(correlation_data["yesterday_count"], correlation_data["complaint_count"])

print("Correlation:", round(value, 3))
print("P-value:", corr_p)
```
```python
plt.figure(figsize=(7, 5))

plt.scatter(correlation_data["yesterday_count"], correlation_data["complaint_count"], alpha=0.3)

x = correlation_data["yesterday_count"]
y = correlation_data["complaint_count"]
m, b = np.polyfit(x, y, 1)

plt.plot(x, m*x + b)

plt.title("Today's vs. Yesterday's Rodent Complaints", fontsize=14, fontweight="bold", pad=12)
plt.tight_layout()
plt.xlabel("Yesterday's Complaint Count")
plt.ylabel("Today's Complaint Count")

ax = plt.gca()
ax.collections[0].set_color("teal")
ax.lines[0].set_color("darkorange")
ax.lines[0].set_linewidth(2.5)
ax.set_facecolor("#F8FAFC")
ax.set_axisbelow(True)
ax.grid(linestyle="--", alpha=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.lines[0].set_label(f"Trend line (r = {x.corr(y):.3f})")
ax.legend(frameon=False)
plt.show()
```
# Machine Learning Analysis
```python
# One row per day
daily_complaint_series = daily_counts.set_index("created_date")["complaint_count"]
daily_complaint_series

# Input features
X = pd.DataFrame(index=daily_complaint_series.index)
X["yesterday_count"] = daily_complaint_series.shift(1)
X["last_week_count"] = daily_complaint_series.shift(7)
X["last_7_day_average"] = daily_complaint_series.shift(1).rolling(7).mean()

# Add a day of week
X["day_of_week"] = X.index.day_name()

X = pd.get_dummies(X, columns=["day_of_week"], drop_first=True, dtype=int)

# Remove first week rows with no previous data
X = X.dropna()

# Actual daily complaint count
y = daily_complaint_series.loc[X.index]

X.head()
```
```python
# Using 2021 to 2023 for training and 2024 for validation
train = X.index < "2024-01-01"
val = X.index.year == 2024

# Linear Regression
lr = LinearRegression()
lr.fit(X[train], y[train])
lr_pred = lr.predict(X[val])

print("Linear Regression")
print("MAE:", round(mean_absolute_error(y[val], lr_pred), 3))
print("R²:", round(r2_score(y[val], lr_pred), 3))
print('********************')

# Random Forest
rf = RandomForestRegressor(random_state=47)
rf.fit(X[train], y[train])
rf_pred = rf.predict(X[val])

print("Random Forest")
print("MAE:", round(mean_absolute_error(y[val], rf_pred), 3))
print("R²:", round(r2_score(y[val], rf_pred), 3))
print('********************')


# Gradient Boosting
gradient_model = GradientBoostingRegressor(random_state=47)
gradient_model.fit(X[train], y[train])
gradient_pred = gradient_model.predict(X[val])

print("Gradient Boosting")
print("MAE:", round(mean_absolute_error(y[val], gradient_pred), 3))
print("R²:", round(r2_score(y[val], gradient_pred), 3))
```
```python
# Train on all data before 2025 and predict 2025
model = GradientBoostingRegressor(random_state=47)

train = X.index < "2025-01-01"
test = X.index.year == 2025

model.fit(X[train], y[train])

pred_2025 = model.predict(X[test])
actual_2025 = y[test]

print("MAE:", round(mean_absolute_error(actual_2025, pred_2025), 3))
print("R²:", round(r2_score(actual_2025, pred_2025), 3))
```python
# Actual vs predicted table
results = pd.DataFrame({"Actual": actual_2025,"Predicted": pred_2025})
results.head(15)
```
```python
# Create a blank canvas for the model diagram
fig, ax = plt.subplots(figsize=(8.2, 2.8))
fig.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(0, 10), ylim=(0, 4))
ax.axis("off")


def draw_box(x, y, width, height, label, highlight=False):
    box = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=.05,rounding_size=.10",
        edgecolor="#365f6a",
        facecolor="#285e66" if highlight else "#edf4f4",
        linewidth=1.1,
    )
    ax.add_patch(box)
    ax.text(
        x + width / 2, y + height / 2, label,
        ha="center", va="center",
        linespacing=1.32, fontsize=11.6,
        color="white" if highlight else "#133641",
        fontweight="bold" if highlight else "regular",
    )


def draw_arrow(start, end):
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle="-|>", mutation_scale=12,
        color="#46606d", linewidth=1.6,
    )
    ax.add_patch(arrow)


# Left: the information available before the forecast day begins
draw_box(
    0.12, 2.09, 3.03, 1.65,
    "Past request counts\nYesterday • Seven days ago\nPrevious seven-day average",
)
draw_box(
    0.12, 0.23, 3.03, 1.17,
    "Target date\nDay-of-week indicators",
)

# Middle: the model selected using the 2024 validation results
draw_box(
    3.92, 1.02, 2.66, 2.00,
    "Gradient boosting\nSelected on 2024 data\nRefit through 2024",
    highlight=True,
)

# Right: the forecast produced for each day in the test year
draw_box(
    7.34, 1.26, 2.48, 1.51,
    "2025 test\nOne citywide request\nforecast per day",
)

# Connect both inputs to the model, then the model to its forecast
draw_arrow((3.21, 2.90), (3.85, 2.38))
draw_arrow((3.21, 0.84), (3.85, 1.57))
draw_arrow((6.65, 2.01), (7.28, 2.01))

fig.savefig("Figure_4_Model_Workflow.png", dpi=200, facecolor="white")
plt.show()
```
# Visualizations
```python
plt.figure(figsize=(12, 5))
plt.plot(results.index, results['Actual'], label = 'Actual')
plt.plot(results.index, results['Predicted'], label = 'Predicted')

plt.title('Predicted vs Actual Daily Rodent Complaints in 2025')
plt.xlabel('Date')
plt.ylabel('Complaints (per Day)')
plt.legend()
plt.show()
```
```python
# Histogram of the Difference Between Predicted and Actual Values
plt.figure(figsize=(12, 5))
results['Difference'] = abs(round(results.Actual - results.Predicted, 0))
sns.histplot(results['Difference'])
plt.ylabel('Number of Days')
plt.xlabel('Absolute forecast error (requests, rounded)')
plt.title('Difference Between Actual and Predicted Value')
plt.show()
```
```python
plt.figure(figsize=(12, 5))
results['Month'] = results.index.month
sns.boxplot(data = results, x = 'Month', y = 'Difference')
plt.title('Distribution of Differences Between Predicted and Actual Values')
plt.xlabel('Month')
plt.show()
```
# Insights and Conclusions

