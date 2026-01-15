import pandas as pd

matches = pd.read_csv("matches.csv")
deliveries = pd.read_csv("deliveries.csv")

print(matches.info())
print(matches.isnull().sum())

print(deliveries.info())
print(deliveries.isnull().sum())

matches.drop(
    columns=["umpire1", "umpire2"],
    inplace=True,
    errors="ignore"
)

deliveries.drop(
    columns=["player_dismissed"],
    inplace=True,
    errors="ignore"
)

matches["city"] = matches["city"].fillna("Unknown")
matches = matches.dropna(subset=["winner"])
matches["player_of_match"] = matches["player_of_match"].fillna("Not Available")

numeric_cols = ["bye_runs", "legbye_runs", "noball_runs", "penalty_runs"]
for col in numeric_cols:
    if col in deliveries.columns:
        deliveries[col] = deliveries[col].fillna(0)

deliveries["wicket_type"] = deliveries["wicket_type"].fillna("None")
deliveries["fielder"] = deliveries["fielder"].fillna("Not Involved")

print(matches.isnull().sum())
print(deliveries.isnull().sum())

matches.to_csv("matches_cleaned.csv", index=False)
deliveries.to_csv("deliveries_cleaned.csv", index=False)
