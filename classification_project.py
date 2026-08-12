

import pandas as pd 
import numpy as np 
import os 



import matplotlib.pyplot as plt 
import seaborn as sns

from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler 
from imblearn.over_sampling import RandomOverSampler 
from sklearn.decomposition import PCA 


from sklearn.neighbors import KNeighborsClassifier 
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


import tensorflow
from tensorflow import keras
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

from sklearn.metrics import accuracy_score 



import pandas as pd
import numpy as np
import os

social_ads_data = pd.read_csv("Social_Network_Ads.csv")





social_ads_data.head()





social_ads_data.shape





social_ads_data.ndim





count = social_ads_data['Purchased'].value_counts().rename('count')
percent = social_ads_data['Purchased'].value_counts(normalize=True).rename('%').mul(100)





social_ads_data["EstimatedSalary"].value_counts()





bins = [0, 40000, 70000, float('inf')]
labels = ['low', 'medium', 'high']
social_ads_data['salary_category'] = pd.cut(social_ads_data['EstimatedSalary'], bins=bins, labels=labels)


sns.countplot(data=social_ads_data, x='salary_category')
plt.title('Salary Distribution')





social_ads_data.info()





social_ads_data.describe()





social_ads_data.columns





social_ads_data["Purchased"].value_counts()




print('Missing data sum:')
print(social_ads_data.isnull().sum())

print('\nMissing data percentage (%):')
print((social_ads_data.isnull().sum() / len(social_ads_data)) * 100)





cat_features = [feature for feature in social_ads_data.columns if social_ads_data[feature].dtypes == 'O']

print('Number of categorical variables:', len(cat_features))
print('*' * 80)
print('Categorical variables column names:', cat_features)





numerical_features = [feature for feature in social_ads_data.columns if social_ads_data[feature].dtypes != 'O']

print('Number of numerical variables:', len(numerical_features))
print('*' * 80)
print('Numerical Variables Columns:', numerical_features)





social_ads_data.duplicated().sum()





social_ads_data.drop_duplicates(inplace=True)
social_ads_data.shape




social_ads_data['Gender'].unique()





social_ads_data['Age'].nunique()





social_ads_data['Age'].sample(10)





social_ads_data['Gender'].unique()




social_ads_data['Age'].unique()




social_ads_data['EstimatedSalary'].unique()





social_ads_data['Age'].unique()





print(social_ads_data.columns)





social_ads_data['EstimatedSalary'].unique()




social_ads_data.columns





social_ads_data['Purchased'].unique()





social_ads_data['salary_category'].nunique()





social_ads_data['User ID'].unique()




corr = social_ads_data.select_dtypes(include='number').corr()


print(social_ads_data.dtypes)


plt.figure(figsize=(10, 8))
sns.heatmap(data=corr, annot=True, cmap='Spectral').set(title="Correlation Matrix")
plt.show()





corr_matrix = social_ads_data.select_dtypes(include='number').corr().round(2)
print(corr_matrix)






mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

plt.figure(figsize=(10, 10))
sns.heatmap(corr_matrix, center=0, vmin=-1, vmax=1, mask=mask, annot=True, cmap='BrBG')
plt.title("Correlation Matrix - Social Network Ads")
plt.show()





for col in numerical_features:
    plt.figure(figsize=(6, 3), dpi=100)
    sns.barplot(data=social_ads_data, x='Purchased', y=col, hue='Purchased', palette='gist_rainbow_r')
    plt.title(f'{col} by Purchased')
    plt.xlabel('Purchased')
    plt.ylabel(col)
    plt.tight_layout()
    plt.show()




for col in numerical_features:
    plt.figure(figsize=(6, 3), dpi=100)
    sns.barplot(data=social_ads_data, x='Purchased', y=col, hue='Purchased', palette='gist_rainbow_r', legend=False)
    plt.title(f'{col} by Purchased')
    plt.xlabel('Purchased')
    plt.ylabel(col)
    plt.tight_layout()
    plt.show()





train = social_ads_data.drop(['Gender'], axis=1)
print(train.head())




train.columns




train.shape





train.info()





train_data_cat = train.select_dtypes(include='object')
train_data_num = train.select_dtypes(include='number')





train_data_cat.head(3)





train_data_num.head(3)




train_data_cat = train.select_dtypes(include='object')




if len(train_data_cat.columns) > 0:
    train_data_cat_encoded = pd.get_dummies(train_data_cat, columns=train_data_cat.columns.to_list())
else:
    print("No categorical columns to encode.")
    train_data_cat_encoded = train_data_cat  # empty DataFrame





data = pd.concat([train_data_cat_encoded, train_data_num], axis=1, join="outer")
data.head()





y = data['Purchased']         
X = data.drop(['Purchased'], axis=1)  





print(y.shape)
print(X.shape)





from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)





X




from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=7)




X_train.shape, X_test.shape





accuracy = {}




scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


lr = LogisticRegression(max_iter=200)
lr.fit(X_train_scaled, y_train)


y_pred1 = lr.predict(X_test_scaled)


accuracy = {}
accuracy[str(lr)] = accuracy_score(y_test, y_pred1) * 100
print("Accuracy:", accuracy[str(lr)])





from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred1)
conf_matrix = pd.DataFrame(data=cm, columns=['Predicted:0', 'Predicted:1'], index=['Actual:0', 'Actual:1'])
plt.figure(figsize=(8, 5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap="YlGnBu")
plt.title("Confusion Matrix")
plt.show()





from sklearn.metrics import classification_report
print(classification_report(y_test,y_pred1))




from sklearn.metrics import classification_report
print(classification_report(y_test,y_pred1, zero_division=1))  





from sklearn.pipeline import Pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression())
])
pipeline.fit(X_train, y_train)
y_pred_test = pipeline.predict(X_test)

test = pd.DataFrame({
    'Actual': y_test,
    'Y test predicted': y_pred_test
})
print(test.head())





test.sample(10)





dtc = DecisionTreeClassifier(max_depth=3)
dtc.fit(X_train, y_train)
y_pred2 = dtc.predict(X_test)
print(accuracy_score(y_test, y_pred2))
accuracy[str(dtc)] = accuracy_score(y_test, y_pred2)*100





from sklearn.metrics import confusion_matrix

cm=confusion_matrix(y_test,y_pred2)

conf_matrix=pd.DataFrame(data=cm,columns=['Predicted:0','Predicted:1'],index=['Actual:0','Actual:1'])
plt.figure(figsize = (8,5))
sns.heatmap(conf_matrix, annot=True,fmt='d',cmap="YlGnBu")



print(classification_report(y_test,y_pred2))





y_pred_test = dtc.predict(X_test)

test = pd.DataFrame({
    'Actual':y_test,
    'Y test predicted':y_pred_test
})





test.head(5)




rfc = RandomForestClassifier(max_depth=5)
rfc.fit(X_train, y_train)
y_pred3 = rfc.predict(X_test)
print(accuracy_score(y_test, y_pred3))
accuracy[str(rfc)] = accuracy_score(y_test, y_pred3)*100




from sklearn.metrics import confusion_matrix

cm=confusion_matrix(y_test,y_pred3)

conf_matrix=pd.DataFrame(data=cm,columns=['Predicted:0','Predicted:1'],index=['Actual:0','Actual:1'])
plt.figure(figsize = (8,5))
sns.heatmap(conf_matrix, annot=True,fmt='d',cmap="YlGnBu")





from sklearn.ensemble import GradientBoostingClassifier
gbc = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1)
gbc.fit(X_train, y_train)
y_pred4 = gbc.predict(X_test)
print(accuracy_score(y_test, y_pred4))
accuracy[str(gbc)] = accuracy_score(y_test, y_pred4)*100





from sklearn.metrics import confusion_matrix

cm=confusion_matrix(y_test,y_pred4)

conf_matrix=pd.DataFrame(data=cm,columns=['Predicted:0','Predicted:1'],index=['Actual:0','Actual:1'])
plt.figure(figsize = (8,5))
sns.heatmap(conf_matrix, annot=True,fmt='d',cmap="YlGnBu")





from sklearn.svm import SVC
svc = SVC()
svc.fit(X_train, y_train)
y_pred5 = svc.predict(X_test)
print(accuracy_score(y_test, y_pred5))
accuracy[str(svc)] = accuracy_score(y_test, y_pred5)*100





from sklearn.metrics import confusion_matrix

cm=confusion_matrix(y_test,y_pred5)

conf_matrix=pd.DataFrame(data=cm,columns=['Predicted:0','Predicted:1'],index=['Actual:0','Actual:1'])
plt.figure(figsize = (8,5))
sns.heatmap(conf_matrix, annot=True,fmt='d',cmap="YlGnBu")




accuracy





from imblearn.over_sampling import SMOTE





smote = SMOTE()

X1, y1 = smote.fit_resample(X, y)

X1.shape, y1.shape 





df=pd.DataFrame(X1)
df.head()





X_train, X_test, y_train, y_test = train_test_split(X1,y1, test_size=0.3 ,shuffle = True,random_state = 3)





print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)





from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline

lr_pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))

lr_pipeline.fit(X_train, y_train)
y_pred1 = lr_pipeline.predict(X_test)

print(accuracy_score(y_test, y_pred1))
accuracy[str(lr_pipeline)] = accuracy_score(y_test, y_pred1) * 100





lr = LogisticRegression(max_iter=500, solver='liblinear')





from sklearn.metrics import confusion_matrix

cm=confusion_matrix(y_test,y_pred1)

conf_matrix=pd.DataFrame(data=cm,columns=['Predicted:0','Predicted:1'],index=['Actual:0','Actual:1'])
plt.figure(figsize = (8,5))
sns.heatmap(conf_matrix, annot=True,fmt='d',cmap="YlGnBu")





print(classification_report(y_test,y_pred1))


# In[429]:


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import pandas as pd


lr_pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)


lr_pipeline.fit(X_train, y_train)
y_pred_test = lr_pipeline.predict(X_test)

test = pd.DataFrame({
    'Actual': y_test.values,
    'Y test predicted': y_pred_test
})

print(test.head())


# In[430]:


test.head()


# In[431]:


knn_model = KNeighborsClassifier(n_neighbors=3)
knn_model.fit(X_train,y_train)
knn_predict = knn_model.predict(X_test)
print(accuracy_score(y_test, knn_predict))
accuracy[str(lr)] = accuracy_score(y_test, knn_predict)*100


# In[432]:


from sklearn.metrics import confusion_matrix

cm=confusion_matrix(y_test,knn_predict)

conf_matrix=pd.DataFrame(data=cm,columns=['Predicted:0','Predicted:1'],index=['Actual:0','Actual:1'])
plt.figure(figsize = (8,5))
sns.heatmap(conf_matrix, annot=True,fmt='d',cmap="YlGnBu")


# In[433]:


print(classification_report(y_test,knn_predict))


# In[434]:


y_pred_test = knn_model.predict(X_test)

test = pd.DataFrame({
    'Actual':y_test,
    'Y test predicted':y_pred_test
})


# In[435]:


test.sample(10)


# # Deep Learning

# In[436]:


import tensorflow as tf
from tensorflow import keras


# # Create Neural Network
# 
# 
# 
# 
# 
# 
# Creating sequnetial ANN Network
# Creating 5 layers Network
# Activation is "Relu"
# Last layer is output layer
# Problem is binary classification thats way output node is 1 and activation is "sigmoid"

# In[437]:


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# In[438]:


from keras.models import Sequential
from keras.layers import Dense, Dropout

model = Sequential()
model.add(Input(shape=(X_train_scaled.shape[1],)))
model.add(Dense(128, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(1, activation='sigmoid'))



# In[439]:


from tensorflow.keras.optimizers import Adam
model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])


# compile method takes three arguments
# loss >> binary crossentropy
# optimizer >> adam
# matrix >> accuracy

# In[440]:


model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.fit(X_train_scaled, y_train, epochs=50, batch_size=32, validation_split=0.2)


# 
# epochs = 100
# batch size = 100

# In[441]:


loss, accuracy = model.evaluate(X_test_scaled, y_test)
print("Neural Network Accuracy:", accuracy)


# In[442]:


from keras.models import Sequential
from keras.layers import Input, Dense

input_dim = X_train.shape[1]

model = Sequential()
model.add(Input(shape=(input_dim,)))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='sigmoid')) 


# In[454]:


from sklearn.preprocessing import StandardScaler
import numpy as np


# In[455]:


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# In[456]:


X_train_scaled = X_train_scaled.astype(np.float32)
X_test_scaled = X_test_scaled.astype(np.float32)
y_train = y_train.astype(np.float32)
y_test = y_test.astype(np.float32)


# In[457]:


from keras.models import Sequential
from keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam

model = Sequential()
model.add(Input(shape=(X_train_scaled.shape[1],)))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='sigmoid'))


# In[458]:


model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])
model.fit(X_train_scaled, y_train, epochs=20, batch_size=32)


# In[459]:


loss, accuracy = model.evaluate(X_test_scaled, y_test)
print(f"Final Accuracy: {accuracy:.4f}")


# In[460]:


model.evaluate(X_test, y_test)


# In[461]:


y_pred_prob = model.predict(X_test_scaled).flatten()


y_pred = np.round(y_pred_prob)


print("Predicted labels:", y_pred[:11])
print("Actual labels:   ", y_test[:11].values)  


print(classification_report(y_test, y_pred))


# In[462]:


from sklearn.metrics import confusion_matrix


cm = confusion_matrix(y_test, y_pred)
conf_matrix = pd.DataFrame(data=cm, columns=['Predicted:0', 'Predicted:1'], index=['Actual:0', 'Actual:1'])

plt.figure(figsize=(8, 5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap="YlGnBu")
plt.title("Confusion Matrix - Social Network Ads")
plt.show()


# .Creating sequnetial ANN Network
# .Creating 5 layers Network
# .Activation is "Relu"
# .Adding Dropout layer
# .Last layer is output layer
# .Problem is binary classification thats way output node is 1 and activation is "sigmoid"

# from keras.models import Sequential
# from keras.layers import Dense,Dropout
# from tensorflow.keras.optimizers import Adam
# from tensorflow.keras.losses import BinaryCrossentropy
# model = Sequential()
# model.add(Dense(512,activation='relu',input_shape=(21,)))
# model.add(Dense(512,activation='relu'))
# model.add(Dropout(0.5))
# model.add(Dense(256,activation='relu'))
# model.add(Dense(256,activation='relu'))
# model.add(Dropout(0.5))
# model.add(Dense(128,activation='relu'))
# model.add(Dense(128,activation='relu'))
# model.add(Dropout(0.5))
# model.add(Dense(1,activation = 'sigmoid'))
# model.summary()

# In[463]:


from tensorflow.keras.optimizers import Adam

model.compile(
    loss="binary_crossentropy",
    optimizer=Adam(learning_rate=0.0001),
    metrics=['accuracy']
)


# # Testing the model

# In[464]:


model.evaluate(X_test, y_test)


# In[465]:


y_pred = model.predict(X_test_scaled).flatten()
y_pred = np.round(y_pred)


print("Predicted:", y_pred[:11])
print("Actual:   ", y_test[:11].values)


from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred, zero_division=0))



# # Confusion Matrix

# In[466]:


from sklearn.metrics import confusion_matrix

cm=confusion_matrix(y_test, y_pred)

conf_matrix=pd.DataFrame(data=cm,columns=['Predicted:0','Predicted:1'],index=['Actual:0','Actual:1'])
plt.figure(figsize = (8,5))
sns.heatmap(conf_matrix, annot=True,fmt='d',cmap="YlGnBu")


# In[467]:


from sklearn.ensemble import RandomForestClassifier

clf = RandomForestClassifier()
clf.fit(X_train_scaled, y_train)
print("Accuracy:", clf.score(X_test_scaled, y_test))


# In[ ]:





# In[ ]:





# In[ ]:




