# Predicting NYC Rodent Service Complaints
Collaborators: Moataz Abdelaziz, Joseph Louis, Cyndie Jean, and Autumn Salcedo

# 1. Introduction

We are using the NYC 311 Service Request dataset from NYC Open Data. We will focus on rodent complaints from 2021-2025. We choose this topic for numerous reasons. First, the dataset is quite large and it deals with real-life problems. With a dataset this large, it will require us to do some data processing and cleaning. That will be discussed in further details in the next section. The second reason we choose to work with data from New York City (NYC) specifically is because as a group, we all had similar experiences of seeing rodents across NYC. Rodents are something that is common in NYC, and it is even synonymous when people think of a big city like NYC.

With this dataset, our main goal is to analyze temporal and spatial patterns of rodent complaints. We will also explore whether historical data can make future predictions regarding rodent complaint trends. We will touch on the following questions:
- How do the number of rodent complaints per day differ between weekdays and weekends?
- Does the number of daily complaints vary by NYC borough?
- Is there any relationship between today's and yesterday's rodent complaint count?
- To what extent can we use previous rodent complaint counts to predict the count for what comes next day?
  
Understanding these patterns/relationships will help us pinpoint time and places with high quantities of complaints.

# 2. Data Preprocessing and Data Cleaning
For our dataset, we will be using data from [NYC Open Data](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9/about_data). We will go to the Data tab, and then click on the Action drop-down to choose query data. It will bring us to a page where we can filter the dataset. We will add the following filters:
- Created Date is between January 1, 2021 and December 31,2025
- Problem (formerly Complaint Type) is Rodent

Once those filters have been applied, you can go ahead and click export. Once the file is downloaded as a CSV, you can save it as "queryed_dataset.csv" There should be 19,716 records reported using the filters. In order to complete this project we will be using the following imports.
 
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
df = pd.read_csv(
    "queryed_dataset.csv",
    dtype={"Incident Zip": str, "Additional Details": str, "BBL": str},
    low_memory=False,
)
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
    Output: (192716, 44) ['unique_key', 'created_date', 'closed_date', 'agency', 'agency_name', 'complaint_type', 'descriptor', 'additional_details', 'location_type', 'incident_zip', 'incident_address', 'street_name', 'cross_street_1', 'cross_street_2', 'intersection_street_1', 'intersection_street_2', 'address_type', 'city', 'landmark', 'facility_type', 'status', 'due_date', 'resolution_description', 'resolution_action_updated_date', 'community_board', 'council_district', 'police_precinct', 'bbl', 'borough', 'x_coordinate_state_plane', 'y_coordinate_state_plane', 'open_data_channel_type', 'park_facility_name', 'park_borough', 'vehicle_type', 'taxi_company_borough', 'taxi_pick_up_location', 'bridge_highway_name', 'bridge_highway_direction', 'road_ramp', 'bridge_highway_segment', 'latitude', 'longitude', 'location']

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
**Output:**
```text
Number of Complaints and Columns
(192716, 53)
unique_key                                object
created_date                      datetime64[ns]
closed_date                       datetime64[ns]
agency                                    object
agency_name                               object
complaint_type                            object
descriptor                              category
additional_details                      category
location_type                           category
incident_zip                              object
incident_address                          object
street_name                               object
cross_street_1                            object
cross_street_2                            object
intersection_street_1                     object
intersection_street_2                     object
address_type                            category
city                                    category
landmark                                  object
facility_type                            float64
status                                  category
due_date                                 float64
resolution_description                    object
resolution_action_updated_date    datetime64[ns]
community_board                           object
council_district                           Int64
police_precinct                            Int64
bbl                                       object
borough                                 category
x_coordinate_state_plane                   Int64
y_coordinate_state_plane                   Int64
open_data_channel_type                  category
park_facility_name                        object
park_borough                              object
vehicle_type                             float64
taxi_company_borough                     float64
taxi_pick_up_location                    float64
bridge_highway_name                      float64
bridge_highway_direction                 float64
road_ramp                                float64
bridge_highway_segment                   float64
latitude                                 float64
longitude                                float64
location                                  object
year                                       int32
month                                      int32
year_month                             period[M]
day_of_week                             category
hour                                       int32
season                                  category
resolution_days                          float64
community_board_num                        Int64
inspection_outcome                      category
```
After we have parsed and transformed the data, we can now organize the data a bit.

```python
df.info()
df = df.dropna(axis = 1, how = 'all') #drops all the columns with empty values.
df.columns
```
**Output:**
```text
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 192716 entries, 0 to 192715
Data columns (total 53 columns):
 #   Column                          Non-Null Count   Dtype         
---  ------                          --------------   -----         
 0   unique_key                      192716 non-null  object        
 1   created_date                    192716 non-null  datetime64[ns]
 2   closed_date                     186874 non-null  datetime64[ns]
 3   agency                          192716 non-null  object        
 4   agency_name                     192716 non-null  object        
 5   complaint_type                  192716 non-null  object        
 6   descriptor                      192716 non-null  category      
 7   additional_details              6082 non-null    category      
 8   location_type                   192716 non-null  category      
 9   incident_zip                    192714 non-null  object        
 10  incident_address                192716 non-null  object        
 11  street_name                     192716 non-null  object        
 12  cross_street_1                  192453 non-null  object        
 13  cross_street_2                  192567 non-null  object        
 14  intersection_street_1           192439 non-null  object        
 15  intersection_street_2           192555 non-null  object        
 16  address_type                    192716 non-null  category      
 17  city                            190032 non-null  category      
 18  landmark                        184136 non-null  object        
 19  facility_type                   0 non-null       float64       
 20  status                          192716 non-null  category      
 21  due_date                        0 non-null       float64       
 22  resolution_description          185677 non-null  object        
 23  resolution_action_updated_date  186870 non-null  datetime64[ns]
 24  community_board                 192714 non-null  object        
 25  council_district                191482 non-null  Int64         
 26  police_precinct                 192467 non-null  Int64         
 27  bbl                             185973 non-null  object        
 28  borough                         192714 non-null  category      
 29  x_coordinate_state_plane        191486 non-null  Int64         
 30  y_coordinate_state_plane        191488 non-null  Int64         
 31  open_data_channel_type          192716 non-null  category      
 32  park_facility_name              192716 non-null  object        
 33  park_borough                    192714 non-null  object        
 34  vehicle_type                    0 non-null       float64       
 35  taxi_company_borough            0 non-null       float64       
 36  taxi_pick_up_location           0 non-null       float64       
 37  bridge_highway_name             0 non-null       float64       
 38  bridge_highway_direction        0 non-null       float64       
 39  road_ramp                       0 non-null       float64       
 40  bridge_highway_segment          0 non-null       float64       
 41  latitude                        191486 non-null  float64       
 42  longitude                       191486 non-null  float64       
 43  location                        191486 non-null  object        
 44  year                            192716 non-null  int32         
 45  month                           192716 non-null  int32         
 46  year_month                      192716 non-null  period[M]     
 47  day_of_week                     192716 non-null  category      
 48  hour                            192716 non-null  int32         
 49  season                          192716 non-null  category      
 50  resolution_days                 186874 non-null  float64       
 51  community_board_num             191926 non-null  Int64         
 52  inspection_outcome              192716 non-null  category      
dtypes: Int64(5), category(11), datetime64[ns](3), float64(12), int32(3), object(18), period[M](1)
memory usage: 62.5+ MB
Index(['unique_key', 'created_date', 'closed_date', 'agency', 'agency_name',
       'complaint_type', 'descriptor', 'additional_details', 'location_type',
       'incident_zip', 'incident_address', 'street_name', 'cross_street_1',
       'cross_street_2', 'intersection_street_1', 'intersection_street_2',
       'address_type', 'city', 'landmark', 'status', 'resolution_description',
       'resolution_action_updated_date', 'community_board', 'council_district',
       'police_precinct', 'bbl', 'borough', 'x_coordinate_state_plane',
       'y_coordinate_state_plane', 'open_data_channel_type',
       'park_facility_name', 'park_borough', 'latitude', 'longitude',
       'location', 'year', 'month', 'year_month', 'day_of_week', 'hour',
       'season', 'resolution_days', 'community_board_num',
       'inspection_outcome'],
      dtype='object')
```
The dataset should now look like this:
```python
df
```
**Output:**
```text
       unique_key        created_date         closed_date agency  \
0        67348969 2025-12-31 21:50:33 2026-01-09 13:44:00  DOHMH   
1        67348967 2025-12-31 21:34:11 2026-01-06 12:12:00  DOHMH   
2        67348968 2025-12-31 20:54:18 2026-01-07 10:54:31  DOHMH   
3        67345388 2025-12-31 20:09:51 2026-01-05 11:25:14  DOHMH   
4        67346580 2025-12-31 19:01:21 2025-12-31 19:01:21  DOHMH   
...           ...                 ...                 ...    ...   
192711   48546584 2021-01-01 12:26:06 2021-01-19 11:01:43  DOHMH   
192712   48545367 2021-01-01 12:07:05 2021-01-13 13:34:04  DOHMH   
192713   48546497 2021-01-01 12:05:11 2021-01-01 12:05:11  DOHMH   
192714   48545333 2021-01-01 09:54:42 2021-01-01 09:54:42  DOHMH   
192715   48545964 2021-01-01 07:18:13 2021-01-12 11:12:00  DOHMH   

                                    agency_name complaint_type  \
0       Department of Health and Mental Hygiene         Rodent   
1       Department of Health and Mental Hygiene         Rodent   
2       Department of Health and Mental Hygiene         Rodent   
3       Department of Health and Mental Hygiene         Rodent   
4       Department of Health and Mental Hygiene         Rodent   
...                                         ...            ...   
192711  Department of Health and Mental Hygiene         Rodent   
192712  Department of Health and Mental Hygiene         Rodent   
192713  Department of Health and Mental Hygiene         Rodent   
192714  Department of Health and Mental Hygiene         Rodent   
192715  Department of Health and Mental Hygiene         Rodent   

                          descriptor                 location_type  \
0                       Rat Sighting  3+ Family Mixed Use Building   
1                       Rat Sighting       3+ Family Apt. Building   
2                       Rat Sighting  3+ Family Mixed Use Building   
3                       Rat Sighting       3+ Family Apt. Building   
4                   Signs of Rodents       3+ Family Apt. Building   
...                              ...                           ...   
192711                  Rat Sighting       3+ Family Apt. Building   
192712              Signs of Rodents       3+ Family Apt. Building   
192713                  Rat Sighting       3+ Family Apt. Building   
192714  Condition Attracting Rodents         Other (Explain Below)   
192715              Signs of Rodents       3+ Family Apt. Building   

       incident_zip          incident_address  ...  \
0             11375   100-25 QUEENS BOULEVARD  ...   
1             11217         539 BERGEN STREET  ...   
2             10025       950 COLUMBUS AVENUE  ...   
3             10473     417 WHITE PLAINS ROAD  ...   
4             11691       1261 CENTRAL AVENUE  ...   
...             ...                       ...  ...   
192711        10463  2630 KINGSBRIDGE TERRACE  ...   
192712        11374             97-07 63 ROAD  ...   
192713        11374             97-07 63 ROAD  ...   
192714        11385        1923 PUTNAM AVENUE  ...   
192715        10035             2400 2 AVENUE  ...   

                                        location  year month year_month  \
0       POINT (-73.853385496661 40.726848344855)  2025    12    2025-12   
1       POINT (-73.972429604795 40.680307572764)  2025    12    2025-12   
2       POINT (-73.962573996857 40.799657556389)  2025    12    2025-12   
3       POINT (-73.856401581506 40.813973029887)  2025    12    2025-12   
4       POINT (-73.748352764612 40.608141255885)  2025    12    2025-12   
...                                          ...   ...   ...        ...   
192711   POINT (-73.90598546285 40.869870725786)  2021     1    2021-01   
192712  POINT (-73.860538333127 40.731084159748)  2021     1    2021-01   
192713  POINT (-73.860538333127 40.731084159748)  2021     1    2021-01   
192714  POINT (-73.903052919081 40.703872317877)  2021     1    2021-01   
192715  POINT (-73.934432308961 40.801434546548)  2021     1    2021-01   

       day_of_week hour  season resolution_days community_board_num  \
0        Wednesday   21  Winter        8.662118                   6   
1        Wednesday   21  Winter        5.609595                   8   
2        Wednesday   20  Winter        6.583484                   7   
3        Wednesday   20  Winter        4.635683                   9   
4        Wednesday   19  Winter        0.000000                  14   
...            ...  ...     ...             ...                 ...   
192711      Friday   12  Winter       17.941400                   7   
192712      Friday   12  Winter       12.060405                   6   
192713      Friday   12  Winter        0.000000                   6   
192714      Friday    9  Winter        0.000000                   5   
192715      Friday    7  Winter       11.162350                  11   

       inspection_outcome  
0        Violations found  
1        Violations found  
2               No access  
3        Violations found  
4               Duplicate  
...                   ...  
192711          Duplicate  
192712          Duplicate  
192713             Passed  
192714             Passed  
192715          Duplicate  

[192716 rows x 43 columns]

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
**Output:**
```text
 landmark                          8580
resolution_description            7039
bbl                               6743
resolution_action_updated_date    5846
closed_date                       5846
resolution_days                   5846
city                              2684
council_district                  1234
x_coordinate_state_plane          1230
latitude                          1230
location                          1230
longitude                         1230
y_coordinate_state_plane          1228
community_board_num                790
intersection_street_1              277
cross_street_1                     263
police_precinct                    249
intersection_street_2              161
cross_street_2                     149
park_borough                         2
incident_zip                         2
community_board                      2
unique_key                           0
agency_name                          0
complaint_type                       0
agency                               0
created_date                         0
street_name                          0
incident_address                     0
location_type                        0
descriptor                           0
borough                              0
status                               0
address_type                         0
open_data_channel_type               0
year                                 0
park_facility_name                   0
month                                0
year_month                           0
hour                                 0
day_of_week                          0
season                               0
inspection_outcome                   0
dtype: int64

```
There are quite a few missing values in this dataset. We will now have to handle the missing values. The first thing we will do is drop the column 'additional_details' since the majority of it is missing.

```python
# Drop additional_details as most of its values are missing
df = df.drop(columns=["additional_details"])
```
```python
df.loc[df["closed_date"].isna(), "status"].value_counts(dropna=False)
# Missing closed dates are still in progress so will keep them
```
**Output:**
```text
 status
In Progress    5844
Unspecified       2
Closed            0
Name: count, dtype: int64

```

```python
df.loc[(df["closed_date"].isna())&(df["status"]=="Unspecified"),["unique_key", "created_date", "status", "resolution_description"]]
# 2 complaints only have unspecified status without resolution information, will keep them as the complaint records are still valid
```
**Output:**
```text
       unique_key        created_date       status resolution_description
123259   55378285 2022-09-12 07:19:17  Unspecified                    NaN
125222   55224677 2022-08-27 14:34:42  Unspecified                    NaN
```

```python
df.loc[df["resolution_description"].isna(),"status"].value_counts(dropna=False)
# inspection_outcome feature labels these as "No resolution recorded"
```
**Output:**
```
 status
In Progress    5844
Closed         1193
Unspecified       2
Name: count, dtype: int64

```
```python
print("Missing landmark:",round(df["landmark"].isna().mean()*100,3))
# Landmark is missing 4.452% of records
```
**Output:**
```text
Missing landmark: 4.452
```
```python
print("Missing BBL %:",round(df["bbl"].isna().mean()*100,3))
# BBL is missing 3.499% of records, not every complaint has it
```
**Output:**
```text
Missing BBL %: 3.499
```
```python
cols = ["latitude", "longitude", "location","x_coordinate_state_plane", "y_coordinate_state_plane"]

(df[cols].isna().mean()*100).round(3)
# Geographic coordinates are missing in only 0.64% of records
```
**Output:**
```text
latitude                    0.638
longitude                   0.638
location                    0.638
x_coordinate_state_plane    0.638
y_coordinate_state_plane    0.637
dtype: float64
```

```python
cols = ["city", "council_district", "community_board_num", "police_precinct", "borough", "incident_zip"]

(df[cols].isna().mean()*100).round(2)
```
**Output:**
```text
city                   1.39
council_district       0.64
community_board_num    0.41
police_precinct        0.13
borough                0.00
incident_zip           0.00
dtype: float64
```
```python
for col in ["borough", "status", "descriptor", "open_data_channel_type"]:
    print(df[col].value_counts(dropna=False))
```
**Output:**
```text
borough
BROOKLYN         71485
MANHATTAN        51529
QUEENS           32374
BRONX            30971
STATEN ISLAND     6345
Unspecified         10
NaN                  2
Name: count, dtype: int64
status
Closed         186632
In Progress      6082
Unspecified         2
Name: count, dtype: int64
descriptor
Rat Sighting                    122051
Condition Attracting Rodents     34469
Signs of Rodents                 22693
Mouse Sighting                   13460
Rodent Bite - PCS Only              43
Name: count, dtype: int64
open_data_channel_type
PHONE     71197
MOBILE    69649
ONLINE    51854
OTHER        16
Name: count, dtype: int64
```
```python
# Replace 2 missing borough values with "Unspecified" category
df["borough"] = df["borough"].fillna("Unspecified")
```
```python
print("Invalid resolution days:", (df["resolution_days"]<0).sum())
df["resolution_days"].describe()
```
**Output:**
```text
Invalid resolution days: 0
count    186870.000000
mean          3.382331
std          13.685673
min           0.000000
25%           0.000000
50%           0.000000
75%           0.933102
max         330.108345
Name: resolution_days, dtype: float64
```

```python
df.loc[df["resolution_days"]<0,["unique_key", "created_date", "closed_date", "status", "resolution_days"]]
```
**Output:**
```text
Empty DataFrame
Columns: [unique_key, created_date, closed_date, status, resolution_days]
Index: []
```

```python
# Fix complaint dates where closed_date is earlier than created_date
invalid_dates = df["closed_date"] < df["created_date"]
df.loc[invalid_dates, "closed_date"] = pd.NaT
df.loc[invalid_dates, "resolution_days"] = pd.NA

print("Dates fixed:",invalid_dates.sum())
```
**Output:**
```text
Dates fixed: 4
```
```python
df.isnull().sum().sort_values(ascending=False)
# closed_date,resolution_days are complaints in progress
# resolution_description when no resolution was recorded
# landmark,bbl,city,coordinates are not there for all complaint
# small missing counts in zip,community board and the rest are not worth deleting valid complaints for
```
**Output:**
```text
landmark                          8580
resolution_description            7039
bbl                               6743
resolution_action_updated_date    5846
closed_date                       5846
resolution_days                   5846
city                              2684
council_district                  1234
x_coordinate_state_plane          1230
latitude                          1230
location                          1230
longitude                         1230
y_coordinate_state_plane          1228
community_board_num                790
intersection_street_1              277
cross_street_1                     263
police_precinct                    249
intersection_street_2              161
cross_street_2                     149
park_borough                         2
incident_zip                         2
community_board                      2
unique_key                           0
agency_name                          0
complaint_type                       0
agency                               0
created_date                         0
street_name                          0
incident_address                     0
location_type                        0
descriptor                           0
borough                              0
status                               0
address_type                         0
open_data_channel_type               0
year                                 0
park_facility_name                   0
month                                0
year_month                           0
hour                                 0
day_of_week                          0
season                               0
inspection_outcome                   0
dtype: int64
```

After all the cleaning this is how our data looks like:
```python
#Final Check
print("Final shape:", df.shape)
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate unique keys:", df["unique_key"].duplicated().sum())
print("Negative resolution days:", (df["resolution_days"]<0).sum())
print("Missing created dates:", df["created_date"].isna().sum())
print(df["complaint_type"].value_counts())
```
**Output:**
```text
Final shape: (192716, 43)
Duplicate rows: 0
Duplicate unique keys: 0
Negative resolution days: 0
Missing created dates: 0
complaint_type
Rodent    192716
Name: count, dtype: int64
```

# 3. Data Exploration and Summary Statistics

We are now going to take a closer look at our data via data exploration and summary statistics. Each row represents a service request submitted and the features for each complaint are the: date, borough, zip code, location, and complaint details. Our dataset contains both numerical and categorical data, so we will have to run different exploratory measures. For our numerical features, we will be looking at the correlation scores across features and the summary statistics. We will also look to see if there are any boroughs that are overrepresented and how that could impact our analysis. The preprocessed data contains 192, 716 records and 44 features. After feature creations, we had a total of 53 features.

```python
# Check correlations between numerical features
check_features = ['year', 'month', 'hour', 'resolution_days', 'latitude', 'longitude', 'x_coordinate_state_plane', 'y_coordinate_state_plane']

df[check_features].corr().round(3)
```
**Output:**
```text
                           year  month   hour  resolution_days  latitude  \
year                      1.000 -0.074  0.007           -0.153    -0.006   
month                    -0.074  1.000 -0.005           -0.018     0.004   
hour                      0.007 -0.005  1.000           -0.000    -0.004   
resolution_days          -0.153 -0.018 -0.000            1.000    -0.071   
latitude                 -0.006  0.004 -0.004           -0.071     1.000   
longitude                -0.001  0.004 -0.016            0.024     0.383   
x_coordinate_state_plane -0.001  0.004 -0.016            0.024     0.382   
y_coordinate_state_plane -0.006  0.004 -0.004           -0.071     1.000   

                          longitude  x_coordinate_state_plane  \
year                         -0.001                    -0.001   
month                         0.004                     0.004   
hour                         -0.016                    -0.016   
resolution_days               0.024                     0.024   
latitude                      0.383                     0.382   
longitude                     1.000                     1.000   
x_coordinate_state_plane      1.000                     1.000   
y_coordinate_state_plane      0.383                     0.382   

                          y_coordinate_state_plane  
year                                        -0.006  
month                                        0.004  
hour                                        -0.004  
resolution_days                             -0.071  
latitude                                     1.000  
longitude                                    0.383  
x_coordinate_state_plane                     0.382  
y_coordinate_state_plane                     1.000  
```

Most of the data have a weak correlation. Years and resolution days have a weak negative correlation of -0.153.

```python
#Dataset overview
print("Date range:", df["created_date"].min(), "to", df["created_date"].max())
print("Rodent complaint types:")
print(df["descriptor"].value_counts())
print("\nComplaints by borough:")
print(df["borough"].value_counts())
```
**Output:**
```text
Date range: 2021-01-01 07:18:13 to 2025-12-31 21:50:33
Rodent complaint types:
descriptor
Rat Sighting                    122051
Condition Attracting Rodents     34469
Signs of Rodents                 22693
Mouse Sighting                   13460
Rodent Bite - PCS Only              43
Name: count, dtype: int64

Complaints by borough:
borough
BROOKLYN         71485
MANHATTAN        51529
QUEENS           32374
BRONX            30971
STATEN ISLAND     6345
Unspecified         12
Name: count, dtype: int64
```
Rat Sighting is the complaint type with the most records, with 122,051 observations recorded. Brooklyn is also the borough with the most complaints recorded, with 71,485 observations.

# 4.1 Hypothesis Test 1: Weekdays v Weekends

For our first hypothesis test, we will be looking to see if there is a difference between the weekdays and weekends. Our null hypothesis is that there is no difference between the average number of complaints during the weekday and the weekend. Our alternative hypothesis is that there is a difference between the average number of complaints during the weekday and the weekend. To run this experiment, we find the number of complaints for the weekday and the weekend. After that we will run a t-test and find the p-value.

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
**Output:**
```text
  created_date  complaint_count day_type
0   2021-01-01               31  Weekday
1   2021-01-02               44  Weekend
2   2021-01-03               62  Weekend
3   2021-01-04               94  Weekday
4   2021-01-05              114  Weekday

Number of days: 1826

Summary by day type:
           count        mean        std   min   25%    50%     75%    max
day_type                                                                 
Weekday   1304.0  116.791411  36.114226  16.0  92.0  116.0  143.00  231.0
Weekend    522.0   77.432950  23.489131  14.0  62.0   78.0   93.75  139.0
```
```python
# Welch’s t-test to see if weekday and weekend means are significantly different (2 groups have different sample sizes,standard deviations)
weekday_counts = daily_counts.loc[daily_counts["day_type"] == "Weekday", "complaint_count"]
weekend_counts = daily_counts.loc[daily_counts["day_type"] == "Weekend", "complaint_count"]

t_stat, p_value = ttest_ind(weekday_counts, weekend_counts, equal_var=False)
print("T-statistic:", round(t_stat, 3))
print("P-value:", p_value)
```
**Output:**
```text
T-statistic: 27.441
P-value: 6.349682741508007e-134
```
We observed a T-statistic score of 27.441 and an extremely small p-value of about 6.3497e-134. With a p-value that small, we can reject our null hypothesis. Daily rodent complaints are significantly higher on the weekdays than the weekends. The average number of complaints per day was 116.8 on the weekdays and 77.4 complaints per day on the weekends. 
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

This [boxplot](https://github.com/cjean12/cjean12.github.io/blob/main/Rodent_Complaint_Weekdays_Weekends.png) shows the daily rodent complaints are higher on the weekdays then the weekends following the Welch's t-test results. We can also see that some days have an unusual high amount of recordings. We decided to keep these values, because it is likely they are valid reportings.

# 4.2 Hypothesis Test 2: ANOVA Borough Comparisons

For our second hypothesis test, we will be comparing the average number of rodent complaints for each borough. Our null hypothesis is that there is no difference between the boroughs on the average number of complaints. Our alternative hypothesis is that there is a difference in the average number of complaints in the boroughs. To run this experiment, we will group the data by each borough and then take the average of each group. Once we have done this, we will run an ANOVA test to calculate the F statistic and p-value.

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
**Output:**
```text
                count       mean        std  min   25%   50%   75%   max
borough                                                                 
BRONX          1826.0  16.961117   7.074951  0.0  12.0  16.0  21.0  45.0
BROOKLYN       1826.0  39.148412  16.163595  2.0  27.0  38.0  50.0  92.0
MANHATTAN      1826.0  28.219606  10.412767  0.0  21.0  27.0  35.0  65.0
QUEENS         1826.0  17.729463   8.507091  1.0  11.0  17.0  23.0  57.0
STATEN ISLAND  1826.0   3.474808   2.767853  0.0   1.0   3.0   5.0  31.0
```
```python
groups = [borough_daily.loc[borough_daily["borough"] == borough,"complaint_count"]
    for borough in ["BROOKLYN","MANHATTAN","QUEENS", "BRONX", "STATEN ISLAND"]]

f_stat, p_value = f_oneway(*groups)

print("F-statistic:", round(f_stat,3))
print("P-value:", "< 0.001" if p_value < 0.001 else p_value)
```
**Output:**
```text
F-statistic: 3268.063
P-value: < 0.001
```
After running an ANOVA test, we got a F-statistic of 3268.063 and a p-value less than 0.001. Since our p-value is less than 0.001, we will reject our null hypothesis. This means that our data shows there is a difference between the boroughs' average daily rodent complaints.

```python
plt.figure(figsize=(9, 5))
boroughs = ["BROOKLYN","MANHATTAN","QUEENS", "BRONX", "STATEN ISLAND"]

data = [borough_daily.loc[borough_daily["borough"] == borough, "complaint_count"] for borough in boroughs]

plt.boxplot(data, tick_labels=boroughs, medianprops={"color": "green"})

plt.title("Daily Rodent Complaints by NYC Borough", fontsize=14, fontweight="bold", pad=12)
plt.tight_layout()
plt.xlabel("Borough")
plt.ylabel("Daily Complaint Count")
ax = plt.gca()
ax.set_axisbelow(True)
ax.grid(linestyle="--", alpha=0.25)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.show()
```
Our [boxplot](https://github.com/cjean12/cjean12.github.io/blob/main/Rodent_Complaint_Daily.png) shows the difference in the daily average rodent complaints. It shows that Brooklyn had the highest average across the 5 boroughs, and Staten Island had the lowest.

# 4.3 Hypothesis Test 3: Correlation Today v Yesterday

For our final hypothesis test, we will look to see if there is a difference between yesterday and today's daily average rodent complaint. In order to do this we will create a yesterday column by shifting the complaint count by one. Once we have done that, we will run a correlation test. Our null hypothesis is that there is no relationship between today and yesterday's rodent complaint count. Our alternative hypothesis is that there is a relationship between today and yesterday's complaint count.

```python
# Previous day's complaint count
daily_counts["yesterday_count"] = daily_counts["complaint_count"].shift(1)
correlation_data = daily_counts.dropna(subset=["complaint_count", "yesterday_count"])
correlation_data[["complaint_count", "yesterday_count"]].head()
```
**Output:**
```text
   complaint_count  yesterday_count
1               44             31.0
2               62             44.0
3               94             62.0
4              114             94.0
5               76            114.0
```

```python
# Pearson correlation
value, corr_p = pearsonr(correlation_data["yesterday_count"], correlation_data["complaint_count"])

print("Correlation:", round(value, 3))
print("P-value:", corr_p)
```
**Output:**
```text
Correlation: 0.675
P-value: 1.3052807227864546e-242
```
After running Pearson's correlation, we got our R<sup>2</sup> of .675 and a p-value of 1.3053e-242. A R<sup>2</sup> score of .675 means there is a moderate positive relationship between yesterday and today's complaint count. A p-value that small means we can reject our null hypothesis, and there is a relationship between yesterday and today's complaint count.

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
ax.collections[0].set_color("green")
ax.lines[0].set_color("red")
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
This [scatter plot](https://github.com/cjean12/cjean12.github.io/blob/main/Correlation.png) along with our trend line shows the moderate positive relationship between today and yesterday's complaint count. When there is a high complaint count the previous day, it is likely there will be a high complaint count the following day.

After running this analysis, we have found that day of the week and previous daily complaint count are important features. Complaints differ from weekdays and weekends, and consecutive days are positively correlated.

# 5. Machine Learning Analysis

For this analysis, we will be looking to answer the following question: Can past complaint counts predict the count of rodent complaints for the next day? Using information from the previous days, the model will predict the next day's complaint count.

For our input we will be using yesterday's count, last week's count, and the average count from the previous 7 days.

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
**Outpput:**
```text
              yesterday_count  last_week_count  last_7_day_average  \
created_date                                                         
2021-01-08               64.0             31.0           69.285714   
2021-01-09               53.0             44.0           72.428571   
2021-01-10               55.0             62.0           74.000000   
2021-01-11               53.0             94.0           72.714286   
2021-01-12               97.0            114.0           73.142857   

              day_of_week_Monday  day_of_week_Saturday  day_of_week_Sunday  \
created_date                                                                 
2021-01-08                     0                     0                   0   
2021-01-09                     0                     1                   0   
2021-01-10                     0                     0                   1   
2021-01-11                     1                     0                   0   
2021-01-12                     0                     0                   0   

              day_of_week_Thursday  day_of_week_Tuesday  day_of_week_Wednesday  
created_date                                                                    
2021-01-08                       0                    0                      0  
2021-01-09                       0                    0                      0  
2021-01-10                       0                    0                      0  
2021-01-11                       0                    0                      0  
2021-01-12                       0                    1                      0  
```

After inputting our features, we will have to choose our model. We are going to train our data to include the years 2021 to 2023, and validate our data using 2024. Since the target is numerical, a regression model will be applied. We will try to run Linear Regression, Random Forest, and Gradient Boosting models and see which one yields the highest mean absolute (MAE) value and R<sup>2</sup> score. Gradient Boosting will be run with the default parameters and the random_state = 47 to ensure reproducibility. To get a better sense of evaluation metrics, you can check out this [User Guide](https://scikit-learn.org/stable/modules/model_evaluation.html).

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
**Output:**
```text
Linear Regression
MAE: 14.275
R²: 0.718
********************
Random Forest
MAE: 15.448
R²: 0.674
********************
Gradient Boosting
MAE: 14.255
R²: 0.726
```
The Gradient Boosting model yielded the lowest MAE with a value of 14.255, and the highest R<sup>2</sup> score of .726. So we will train all our dataset using [Gradient Boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingRegressor.html).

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
```
**Output:**
```text
MAE: 13.411
R²: 0.763
```
```python
# Actual vs predicted table
results = pd.DataFrame({"Actual": actual_2025,"Predicted": pred_2025})
results.head(15)
```
**Output:**
```text
              Actual  Predicted
created_date                   
2025-01-01        53  57.142095
2025-01-02        68  59.671380
2025-01-03        78  60.977976
2025-01-04        57  45.541016
2025-01-05        36  57.598881
2025-01-06        74  53.381470
2025-01-07        84  68.688655
2025-01-08        49  74.616182
2025-01-09        73  59.469794
2025-01-10        67  72.232502
2025-01-11        57  47.580811
2025-01-12        69  65.045828
2025-01-13        96  79.558244
2025-01-14        90  94.816370
2025-01-15        61  91.515434
```

After running a Gradient Boosting Model on the complete dataset, we got a MAE of 13.411 complaints per day and R<sup>2</sup> score of 0.763. That means the model found a strong positive relationship. Some of the predictions were close to the actual values, while some were far from it.

```python
# Create a blank canvas for the model diagram
# Create a blank canvas for the model diagram
fig, ax = plt.subplots(figsize=(9, 3))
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
For each forecast, the model used four inputs known before the day began: yesterday’s complaint count, the count on the same weekday one week earlier, the average daily count over the previous seven days, and the weekday being predicted. See the visual [here](https://github.com/cjean12/cjean12.github.io/blob/main/Figure_4_Model_Workflow.png) We trained three models on 2021–2023 data and selected gradient boosting because it had the lowest mean absolute error on the 2024 validation data. We then retrained it using all eligible dates through 2024. For each day in 2025, the fitted model used the latest observed counts to predict how many rodent complaints the city would receive that day.
 

# 6. Visualizations

We will now use various types of graphs to illustrate our findings. The first will be a line graph to show daily rodent complaints versus the predicted values and actual values.

```python
plt.figure(figsize=(12, 5))
plt.plot(results.index, results['Actual'], color='orange', label = 'Actual')
plt.plot(results.index, results['Predicted'], color='purple', label = 'Predicted')

plt.title('Predicted vs Actual Daily Rodent Complaints in 2025', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Complaints (per Day)')
plt.legend(loc="upper right", frameon=False)
plt.show()
```


This [line plot](https://github.com/cjean12/cjean12.github.io/blob/main/Predicted_v_Actual.png) shows the difference between the observed values and the predicted values. This visual shows that although the model might not have predicted the exact values, it still does a good job since the shape of the predicted values matches the shape of the actual values.

Now, we will create a histogram showing the difference between predicted and actual values.

```python
# Histogram of the Difference Between Predicted and Actual Values
# Histogram of the Difference Between Predicted and Actual Values
plt.figure(figsize=(12, 5))
sns.histplot(
    data=results,
    x="Difference",
    hue=error_group,
    multiple="stack",
    palette={"50 or fewer": "lightpink", "Over 50": "#C2185B"},
    edgecolor="black",
    alpha=0.85)
plt.ylabel('Number of Days')
plt.xlabel('Absolute forecast error (requests, rounded)')
plt.title('Difference Between Actual and Predicted Value', fontweight='bold')
plt.show()
```
In this [histogram](https://github.com/cjean12/cjean12.github.io/blob/main/Difference_Distribution.png), it looks to see the difference between the predicted and actual values. Most of the data has a difference of less than 20. There appears to be a few outliers, since there are some data that has a difference of more than 50.

We will now use a boxplot to show the distribution of differences between predicted and actual values through the year.
```python
plt.figure(figsize=(12, 5))
results['Month'] = results.index.month
sns.boxplot(data = results, x = 'Month', y = 'Difference', color='lightblue', boxprops={'alpha': 0.4},
            medianprops={'color': 'blue', 'linewidth': 2})
plt.title('Distribution of Differences Between Predicted and Actual Values')
plt.xlabel('Month')
plt.grid(axis="y", linestyle="--", alpha=0.25)
plt.show()
```
In this [boxplot](https://github.com/cjean12/cjean12.github.io/blob/main/Difference_Distribution_Monthly.png), it looks to see if there are any outliers of the difference. This plot focuses on each month. This data shows that there are about 10 outliers. This means there are a few days that the model did not predict very well. This could be due to various reasons outside the model's control.

# 7. Insights and Conclusions
  **7.1: Key Findings**

Our data looked at the NYC rodent reports from 2021 to 2025. It covered data from all 5 boroughs. Using this data, we tested multiple hypotheses. Our first null hypothesis was that there is no difference between the mean daily count of reports between the weekday and weekends. After running a t-statistic test, we got an extremely small p-value of 6.3496e-134. Since our p-value is small, we reject the null hypothesis, and there is a difference between the average daily reporting on weekends and weekdays. Our next null hypothesis is that the average daily reporting of rodents is the same across all the boroughs. After running an ANOVA test, we got a F statistic of 3268.063 and a p value of less than 0.01. Since p-value was smaller than 0.05, we rejected the null hypothesis. Meaning there is a difference in the average daily rodent reporting between the 5 boroughs. It seems that Brooklyn had the highest average daily reporting. Our final null hypothesis was that there is no relation between the daily rodent reporting from the current day and the day before. After running a correlation test, we got pearson r 0.675 and a p-value of about 1.3053e-242. The Pearson correlation coefficient shows there is a moderate positive relationship between the prior day and current day average rodent reporting. With a p-value so low, the null hypothesis is rejected, meaning there is a significant positive relationship between the prior day and current day average rodent reporting. Knowing information like when and where have the most complaints, can help government officials know where more resources should be used. It can also impact employees' hours. For example, if there are less complaints made during the weekend then the amount of people scheduled on the weekday is not necessarily needed for the weekend.

After running hypothesis tests, a machine learning model was created. Before finalizing what model would be best for our data, we tried a Linear Regression Model, Random Forest Model, and Gradient Boosting Model. The model that had the lowest mean absolute error (MAE) of about 14.255 was the Gradient Boosting Model. We re-ran the model using all data before 2025 and tested it on the 2025 data. The model got an MAE of 13.411 and an R-squared of 0.763. This means the model explained about 76.3% of the variation in daily rodent complaints.

  **7.2: Connect to Research Question**

The findings indicate that the number of complaints is not consistent across weekdays and weekends, nor across different boroughs. The correlation matrix suggests there is a positive correlation between complaint counts on adjacent days. Meanwhile, the Gradient Boosting model indicated that lagged complaint counts are useful in predicting future complaints, achieving an R-squared of 76. 3% on the 2025 test dataset.

  **7.3: Limitations**

A limitation to this is the data in question is reported rodent sightings and not necessarily actual rodent abundance, and reporting rates could differ across space and time. Other covariates like weather or the state of sanitation weren't accounted for in the model either.

#  8. Limitations

Complaint data from NYC 311 could be subject to bias since certain neighborhoods or individuals might be more prone to file a complaint about rodents than others. Complaint counts do not necessarily represent the real number of rodents and we have used aggregated complaint counts while noting this constraint in our analysis. Therefore, complaint numbers should not be viewed as a direct proxy for the rodent population nor should they be used exclusively in resource allocation decisions.





