import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn. linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
 

sonar_data = pd.read_csv('/Users/poojan/Desktop/programming 1/ML PROJECT 1 - SONAR MINE OR ROCK/Copy of sonar data.csv',header=None)

#print(sonar_data.head())

#print(sonar_data.describe())

X = sonar_data.drop(columns=60, axis=1)

Y = sonar_data[60]

#print(X)
#print(Y)

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.1, stratify=Y, random_state=1)
#print( X_test.shape , X_train.shape,X.shape)

model = LogisticRegression()
model.fit(X_train, Y_train)
X_train_prediction =model.predict(X_train)
training_data_accuracy = accuracy_score(X_train_prediction, Y_train)
#print( 'Accuracy on training data: ', training_data_accuracy)

X_test_prediction = model.predict(X_test)
test_data_accuracy= accuracy_score(X_test_prediction,Y_test)
#print('accuracy on test data: ', test_data_accuracy)
input_data = (0.0333,0.0221,0.0270,0.0481,0.0679,0.0981,0.0843,0.1172,0.0759,0.0920,0.1475,0.0522,0.1119,0.0970,0.1174,0.1678,0.1642,0.1205,0.0494,0.1544,0.3485,0.6146,0.9146,0.9364,0.8677,0.8772,0.8553,0.8833,1.0000,0.8296,0.6601,0.5499,0.5716,0.6859,0.6825,0.5142,0.2750,0.1358,0.1551,0.2646,0.1994,0.1883,0.2746,0.1651,0.0575,0.0695,0.0598,0.0456,0.0021,0.0068,0.0036,0.0022,0.0032,0.0060,0.0054,0.0063,0.0143,0.0132,0.0051,0.0041)
input_data_as_numpy_array = np. asarray(input_data)
input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)
prediction = model.predict(input_data_reshaped)
print(prediction)
if (prediction[0]=='R'):
    print('The object is a Rock')
else:
    print ('The object is a mine')