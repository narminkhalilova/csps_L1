# pw4 session a, step a1: download the concrete dataset and save it locally
# needs internet once: pip install ucimlrepo
import os
from ucimlrepo import fetch_ucirepo

concrete = fetch_ucirepo(id=165)            # 165 = uci id of this dataset
X = concrete.data.features.copy()           # inputs, DataFrame
y = concrete.data.targets.iloc[:, 0].rename("strength")  # output, Series

print(concrete.metadata)
print(concrete.variables)

# order must match concrete.variables
X.columns = ["cement", "slag", "ash", "water", "superplastic",
             "coarse_agg", "fine_agg", "age"]

os.makedirs("data", exist_ok=True)
X.assign(strength=y).to_csv("data/concrete.csv", index=False)
print("saved data/concrete.csv", X.shape)
