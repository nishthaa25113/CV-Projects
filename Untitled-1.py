# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import KNNImputer
from sklearn.preprocessing import OneHotEncoder,PowerTransformer
from sklearn.compose import ColumnTransformer


# %%
df = pd.read_csv("C:\\Users\\ASUS\\Downloads\\dataset.csv")
df

# %%
df.isnull().sum()

# %%
# Replace any variant of null across the full DataFrame first
df.replace(['null', ' null', 'NULL', 'Null'], np.nan, inplace=True)

# Engine
df['Engine'] = df['Engine'].astype(str).str.replace('CC', '', regex=False).str.strip()
df['Engine'] = df['Engine'].replace('nan', np.nan).astype(float)

# Power
# Step 1: Convert everything to string
df['Power'] = df['Power'].astype(str)

# Step 2: Remove unit
df['Power'] = df['Power'].str.replace('bhp', '', regex=False)

# Step 3: Remove whitespace
df['Power'] = df['Power'].str.strip()

# Step 4: Replace all known null strings with actual np.nan
df['Power'] = df['Power'].replace(['null', ' null', 'NULL', 'Null', 'nan'], np.nan)

# Step 5: Now safely convert to float
df['Power'] = df['Power'].astype(float)

# Seats
df['Seats'] = df['Seats'].astype(str).replace('nan', np.nan).astype(float)


# %%
# Sample DataFrame (replace this with your actual data)
# df = pd.read_csv('your_data.csv')

# Conversion factor for CNG
CNG_TO_LITRE_EQUIVALENT = 1.39

def convert_mileage(mileage):
    try:
        value, unit = mileage.split()
        value = float(value)
        if unit == 'km/kg':
            return value / CNG_TO_LITRE_EQUIVALENT
        elif unit == 'kmpl':
            return value
        else:
            return None  # unknown unit
    except:
        return None  # for missing or malformed values

# Apply conversion
df['Mileage_converted(kmpl)'] = df['Mileage'].apply(convert_mileage)

# Drop or keep the original column as needed
# df.drop('Mileage', axis=1, inplace=True)


# %%
num_cols = ['Engine','Power','Mileage_converted(kmpl)','Seats']
imputer = KNNImputer(n_neighbors=5)
df[num_cols] = imputer.fit_transform(df[num_cols])

# %%
df.drop(columns = ['Mileage','New_Price'],inplace=True)

# %%
df['Age'] = df['Year'].apply(lambda x: 2025 - x)
df.drop(columns=['Year'], inplace=True)

# %%
# Split into Company and Model
df['Company'] = df['Name'].str.split().str[0]
# Remove company from name to get model
df['Model'] = df.apply(lambda row: row['Name'].replace(row['Company'], '').strip(), axis=1)


# %%
df['Model'].value_counts()

# %%

model_company_counts = df.groupby('Model')['Company'].nunique()

# Filter models that appear under more than 1 company
non_unique_models = model_company_counts[model_company_counts > 1]

# Show them
print("Models associated with multiple companies:")
print(non_unique_models)


# %%
df.drop(columns = ['Name','Unnamed: 0'],inplace = True)

# %%
df.isnull().sum()

# %%

df['Mileage_converted(kmpl)'] = df['Mileage_converted(kmpl)'].astype(float)
df['Engine'] = df['Engine'].astype(float)
df['Power'] = df['Power'].astype(float)

# %%
cat_columns = df.select_dtypes(include = 'object').columns
for column in cat_columns:
    print(df[column].value_counts())

# %%
df

# %%
# Save DataFrame to CSV
df.to_csv("cleaned_data.csv", index=False)


# %%
X = df.drop(columns='Price')
y = df['Price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# %%
num_cols = ['Engine', 'Power', 'Mileage_converted(kmpl)', 'Seats', 'Age']
cat_cols = ['Company', 'Model','Fuel_Type','Transmission','Owner_Type','Location']

preprocessor = ColumnTransformer([
    ('num', PowerTransformer(),num_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'),cat_cols )
])

# %%


# %%


# %%


# %%



