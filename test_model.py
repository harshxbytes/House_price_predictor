import pickle
model = pickle.load(open("model/model.pkl", "rb"))

sample = [[1200 , 2, 2]]
prediction = model.predict(sample)

print("predicted price:", prediction[0])