import pandas as pd

# Load all files
df1 = pd.read_csv("thumbs_up.csv")
df2 = pd.read_csv("fist.csv")
df3 = pd.read_csv("palm.csv")
df4 = pd.read_csv("victory.csv")

# Combine all
data = pd.concat([df1, df2, df3, df4], ignore_index=True)

# Save final dataset
data.to_csv("dataset.csv", index=False)

print("Dataset combined successfully!")
print("Total samples:", len(data))