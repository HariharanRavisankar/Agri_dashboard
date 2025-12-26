import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# PART 1: DATA LOADING & CLEANING
# ==========================================

# 1. Load the specific file uploaded
file_path = 'ICRISAT-District Level Data.csv'

try:
    # frequent issue with these datasets is encoding, so we try commonly used ones
    df = pd.read_csv(file_path, encoding='ISO-8859-1')
    print("File loaded successfully!")
except UnicodeDecodeError:
    df = pd.read_csv(file_path, encoding='utf-8')
    print("File loaded with utf-8 encoding.")
except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found. Please ensure it is in the same folder.")
    exit()

# 2. Clean Column Names
# This converts "RICE AREA (1000 ha)" to "rice_area_1000ha" automatically
df.columns = (df.columns
              .str.strip()
              .str.lower()
              .str.replace(' ', '_')
              .str.replace('(', '')
              .str.replace(')', '')
              .str.replace('.', '')
              .str.replace('-', '_'))

print("Cleaned Columns:", df.columns.tolist()[:5])  # Print first 5 to verify

# 3. Handle Non-Numeric Data
# Forces numeric columns to be numbers (converts errors/text to NaN then 0)
# We identify columns that likely contain 'area', 'production', or 'yield'
numeric_keywords = ['area', 'production', 'yield']
for col in df.columns:
    if any(keyword in col for keyword in numeric_keywords) or col == 'year':
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

from sqlalchemy import create_engine

print("\n--- Starting SQL Database Loading (SQLAlchemy) ---")

# 1. Create the Database Engine
# This creates a local SQLite database file named 'agri_database.db'.
# To use MySQL later, you would just change this string to: 'mysql+pymysql://user:password@host/db_name'
engine = create_engine('sqlite:///agri_database.db')

# 2. Load Data into SQL Table
# Pandas has built-in support for SQLAlchemy engines.
try:
    df.to_sql('agri_data', engine, if_exists='replace', index=False)
    print("Success: Data loaded into table 'agri_data' using SQLAlchemy.")
except Exception as e:
    print(f"Error loading database: {e}")

# 3. Execute SQL Queries (Answering the Project Questions)
# We use pandas read_sql to execute raw SQL and get the results as a DataFrame (clean table format).

print("\n--- Executing SQL Queries ---")

# Q1: Year-wise Trend of Rice Production (Top 3 States)
sql_q1 = """
SELECT year, state_name, SUM(rice_production_1000_tons) as total_prod
FROM agri_data
WHERE state_name IN (
    SELECT state_name 
    FROM agri_data 
    GROUP BY state_name 
    ORDER BY SUM(rice_production_1000_tons) DESC 
    LIMIT 3
)
GROUP BY year, state_name
ORDER BY year, state_name;
"""
print("\n[SQL] Q1 Result: Top 3 Rice States Trend (Head)")
print(pd.read_sql(sql_q1, engine).head())


# Q2: Top 5 Districts by Wheat Yield Increase (Last 5 Years)
# Note: Syntax varies slightly by DB. This is standard SQL compatible with SQLite/Postgres.
sql_q2 = """
WITH YieldStart AS (
    SELECT dist_name, wheat_yield_kg_per_ha
    FROM agri_data
    WHERE year = (SELECT MAX(year) - 5 FROM agri_data)
),
YieldEnd AS (
    SELECT dist_name, wheat_yield_kg_per_ha
    FROM agri_data
    WHERE year = (SELECT MAX(year) FROM agri_data)
)
SELECT 
    e.dist_name,
    (e.wheat_yield_kg_per_ha - s.wheat_yield_kg_per_ha) as yield_increase
FROM YieldEnd e
JOIN YieldStart s ON e.dist_name = s.dist_name
ORDER BY yield_increase DESC
LIMIT 5;
"""
print("\n[SQL] Q2 Result: Top 5 Districts by Wheat Yield Increase")
print(pd.read_sql(sql_q2, engine))


# Q3: States with Highest Growth in Oilseed Production
sql_q3 = """
SELECT 
    state_name,
    ((SUM(CASE WHEN year = (SELECT MAX(year) FROM agri_data) THEN oilseeds_production_1000_tons ELSE 0 END) -
      SUM(CASE WHEN year = (SELECT MAX(year)-5 FROM agri_data) THEN oilseeds_production_1000_tons ELSE 0 END)) * 100.0 /
      NULLIF(SUM(CASE WHEN year = (SELECT MAX(year)-5 FROM agri_data) THEN oilseeds_production_1000_tons ELSE 0 END), 0)
    ) as growth_rate_percent
FROM agri_data
GROUP BY state_name
ORDER BY growth_rate_percent DESC
LIMIT 5;
"""
print("\n[SQL] Q3 Result: Top States by Oilseed Growth")
print(pd.read_sql(sql_q3, engine))


# Q5: Yearly Production of Cotton (Top 5 States)
sql_q5 = """
SELECT year, state_name, SUM(cotton_production_1000_tons) as cotton_prod
FROM agri_data
WHERE state_name IN (
    SELECT state_name 
    FROM agri_data 
    GROUP BY state_name 
    ORDER BY SUM(cotton_production_1000_tons) DESC 
    LIMIT 5
)
GROUP BY year, state_name
ORDER BY state_name, year;
"""
print("\n[SQL] Q5 Result: Cotton Production Trend (Head)")
print(pd.read_sql(sql_q5, engine).head())


# Q6: Highest Groundnut Production Districts in 2017
sql_q6 = """
SELECT dist_name, state_name, groundnut_production_1000_tons
FROM agri_data
WHERE year = 2017
ORDER BY groundnut_production_1000_tons DESC
LIMIT 5;
"""
print("\n[SQL] Q6 Result: Top Groundnut Districts (2017)")
print(pd.read_sql(sql_q6, engine))


# Q9: Districts with Highest Rice Yield
sql_q9 = """
SELECT dist_name, state_name, MAX(rice_yield_kg_per_ha) as max_yield
FROM agri_data
GROUP BY dist_name, state_name
ORDER BY max_yield DESC
LIMIT 5;
"""
print("\n[SQL] Q9 Result: Top Rice Yield Districts")
print(pd.read_sql(sql_q9, engine))

# Q10: Compare Wheat vs Rice (Top 5 States, Last 10 Years)
sql_q10 = """
SELECT state_name, 
       SUM(rice_production_1000_tons) as total_rice, 
       SUM(wheat_production_1000_tons) as total_wheat
FROM agri_data
WHERE year > (SELECT MAX(year) - 10 FROM agri_data)
  AND state_name IN (
      SELECT state_name 
      FROM agri_data 
      GROUP BY state_name 
      ORDER BY (SUM(rice_production_1000_tons) + SUM(wheat_production_1000_tons)) DESC 
      LIMIT 5
  )
GROUP BY state_name;
"""
print("\n[SQL] Q10 Result: Wheat vs Rice Comparison")
print(pd.read_sql(sql_q10, engine))

eda_filename = 'Cleaned_ICRISAT_Data.csv'
df.to_csv(eda_filename, index=False)
print(f"1. Success: Cleaned Master Data saved as '{eda_filename}' (Use this for Power BI)")
