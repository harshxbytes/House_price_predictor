from load_data import load_data
import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
print("starting training")

df = load_data()
print("data loaded")

df = df.drop(["availability" , "society" , "balcony"], axis = 1, errors = "ignore")

df = df.dropna()

df["bhk"] = df["size"].apply(lambda x: int(str(x).split()[0]))

def convert_sqft(x):
    try:
        if "-" in str(x):
            nums = x.split("-")
            return (float(nums[0]) + float(nums[1])) /2
        return float(x)
    except:
        return None
    
df["total_sqft"] = df["total_sqft"].apply(convert_sqft)

df = df.dropna()


print("after cleaning " , df.shape)

X = df[["total_sqft","bhk","bath"]]
y = df["price"]

X_train , X_test , y_train , y_test = train_test_split(
    X,y , test_size = 0.2 , random_state = 42
)

print("trainig starting ")

model = LinearRegression()
model.fit(X_train , y_train)

print("\n Train Score:", model.score(X_train , y_train))
print("test score:", model.score(X_test , y_test))

os.makedirs("model", exist_ok=True)

with open("model/model.pkl" , "wb") as f:
    pickle.dump(model,f)

print("\n model saved successfully")