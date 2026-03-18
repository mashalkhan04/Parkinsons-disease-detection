import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from tabulate import tabulate



data = pd.read_csv("dataset.csv")

print(data.head())
print(data.shape)


#  getting more information about the dataset
data.info()


# checking for missing values in each column
data.isnull().sum()

# getting some statistical measure about the data
print(data.describe())


# distribution of target variable
print(data['class'].value_counts())


# grouping the data based on the target variable
print(data.groupby('class').mean())


X = data.drop(columns=['class'])
Y = data['class']

print(X)

print(Y)


X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=2
)

print(X.shape, X_train.shape, X_test.shape)


scaler = StandardScaler()
scaler.fit(X_train)

X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)

print(X_train)


#MODEL TRANING
#SUPPORT VECTOR MACHINE


SVM_clf = SVC(kernel='poly', gamma=1.0)

SVM_clf.fit(X_train, Y_train)

SVM_testingData_prediction = SVM_clf.predict(X_test)


#SVM Evalution through different Metric

#ACCURACY

svm_accuracy = accuracy_score(Y_test, SVM_testingData_prediction)

print(svm_accuracy)


#f1_SCORE

svm_f1_score = f1_score(Y_test, SVM_testingData_prediction, average=None)

print(svm_f1_score)

#Confusion matrix


svm_cm = confusion_matrix(Y_test, SVM_testingData_prediction, normalize='true')

print(svm_cm)

sns.heatmap(svm_cm, annot=True, cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

#ALGORITHM: 2

#RANDOM FOREST

RF_clf = RandomForestClassifier(n_estimators=100, criterion='gini', max_depth=15, max_features='sqrt')

RF_clf.fit(X_train, Y_train)

RF_testingData_prediction = RF_clf.predict(X_test)

#Accuracy Random Forest

RF_accuracy = RF_clf.score(X_test, Y_test)
print("Random Forest Accuracy:", RF_accuracy)

#F1 Score 
RF_f1 = f1_score(Y_test, RF_clf.predict(X_test))

print("Random Forest F1 Score:", RF_f1)

#Confusion_Matrix

RF_cm = confusion_matrix(Y_test, RF_clf.predict(X_test))

print("Random Forest Confusion Matrix:")
print(RF_cm)



sns.heatmap(RF_cm, annot=True, fmt='d', cmap='Blues')
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()


#ALGORITHM : 3

#Gradient Boosting Classifier(GBC)

GBC_clf = GradientBoostingClassifier(n_estimators=100, criterion='squared_error', max_depth=3, max_features='log2')

GBC_clf.fit(X_train, Y_train)

GBC_accuracy = GBC_clf.score(X_test, Y_test)

print("Gradient Boosting Accuracy:", GBC_accuracy)


#F! Score
GBC_predictions = GBC_clf.predict(X_test)

GBC_f1 = f1_score(Y_test, GBC_predictions)
print("Gradient Boosting F1 Score:", GBC_f1)

#Get Confusion MATRIX
GBC_cm = confusion_matrix(Y_test, GBC_clf.predict(X_test))

print("Gradient Boosting Confusion Matrix:")
print(GBC_cm)

#Presenting confusion matrix through grapical presentation


sns.heatmap(GBC_cm, annot=True, fmt='d', cmap='Blues')
plt.title("Gradient Boosting Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()



#comparative analysis

col_names = ['Model','Test_Size','Accuracy', 'F1 Score', 'Confusion Matrix']

data = [
    ['SVM', 0.2, 0.89, 0.82, 0.57],
    ['RF', 0.2, 0.88, 0.77, 0.23],
    ['GBC', 0.2, 0.91, 0.81, 0.22],
    ['SVM', 0.25, 0.83, 0.92, 0.52],
    ['RF', 0.25, 0.84, 0.89, 0.25],
    ['GBC', 0.25, 0.88, 0.91, 0.31]
]

print(tabulate(data, headers=col_names, tablefmt='fancy_grid'))


col_names = ['Model','Test_Size','Accuracy', 'f1 score', 'confusion Matrix']

data =  [['SVM',0.3,0.83,0.73,0.48],
        ['RF',0.3,0.85,0.91,0.34],
        ['GBC',0.3,0.86,0.91,0.34],
        ['SVM',0.35,0.85,0.72,0.53],
        ['RF',0.35,0.84,0.92,0.31],
        ['GBC',0.35,0.87,0.91,0.38]]

print(tabulate(data, headers=col_names, tablefmt='fancy_grid'))



col_names = ['Model','Test_Size','Accuracy', 'f1 score', 'confusion Matrix']

data =  [['SVM',0.4,0.83,0.71,0.46],
        ['RF',0.4,0.86,0.84,0.34],
        ['GBC',0.4,0.85,0.89,0.39]]

print(tabulate(data, headers=col_names, tablefmt='fancy_grid'))


#FINAL ACCURACIES

col_names = ['Model','Test_Size','Accuracy','f1 score','Confusion Matrix']

data = [['SVM',0.2,0.89,0.82,0.57],
        ['RF',0.2,0.88,0.77,0.23],
        ['GBC',0.2,0.91,0.81,0.22]]

print(tabulate(data, headers=col_names, tablefmt='fancy_grid'))






