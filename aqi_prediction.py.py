import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVR, SVC
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
df=pd.read_csv("C:/Users/eswar/Downloads/aqi_data.csv")
if 'last_update' in df.columns:
    df['last_update']=pd.to_datetime(df['last_update'],errors='coerce')
df=df.dropna(subset=['pollutant_avg'])
df['pollutant_min']=df['pollutant_min'].fillna(df['pollutant_min'].median())
df['pollutant_max']=df['pollutant_max'].fillna(df['pollutant_max'].median())
feature_cols=['latitude','longitude','pollutant_min','pollutant_max']
X=df[feature_cols]
y=df['pollutant_avg']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)
def eval_model(name,y_true,y_pred):
    mae=mean_absolute_error(y_true,y_pred)
    mse=mean_squared_error(y_true,y_pred)
    rmse=np.sqrt(mse)
    r2=r2_score(y_true,y_pred)
    print(name,mae,mse,rmse,r2)
    return{'Model':name,'MAE':mae,'MSE':mse,'RMSE':rmse,'R2':r2}
results=[]
lr=LinearRegression()
lr.fit(X_train,y_train)
pred_lr=lr.predict(X_test)
results.append(eval_model("Linear Regression",y_test,pred_lr))
svr=SVR(kernel='rbf')
svr.fit(X_train_scaled,y_train)
pred_svr=svr.predict(X_test_scaled)
results.append(eval_model("SVR",y_test,pred_svr))
rf=RandomForestRegressor(n_estimators=200,random_state=42)
rf.fit(X_train,y_train)
pred_rf=rf.predict(X_test)
results.append(eval_model("Random Forest",y_test,pred_rf))
results_df=pd.DataFrame(results)
print(results_df)
plt.bar(results_df['Model'],results_df['RMSE'])
plt.xticks(rotation=15)
plt.show()
bins=[0,50,100,150,200,300,500]
labels=['Good','Satisfactory','Moderate','Poor','Very Poor','Severe']
df['Pollution_Level']=pd.cut(df['pollutant_avg'],bins=bins,labels=labels,include_lowest=True)
df_class=df.dropna(subset=['Pollution_Level'])
Xc=df_class[feature_cols]
yc=df_class['Pollution_Level']
Xc_train,Xc_test,yc_train,yc_test=train_test_split(Xc,yc,test_size=0.2,random_state=42,stratify=yc)
scaler_cls=StandardScaler()
Xc_train_scaled=scaler_cls.fit_transform(Xc_train)
Xc_test_scaled=scaler_cls.transform(Xc_test)
logr=LogisticRegression(max_iter=1000)
logr.fit(Xc_train_scaled,yc_train)
pred_log=logr.predict(Xc_test_scaled)
print("Logistic Regression",accuracy_score(yc_test,pred_log),precision_score(yc_test,pred_log,average='weighted',zero_division=0),recall_score(yc_test,pred_log,average='weighted',zero_division=0),f1_score(yc_test,pred_log,average='weighted',zero_division=0))
print(confusion_matrix(yc_test,pred_log))
print(classification_report(yc_test,pred_log,zero_division=0))
svc=SVC(kernel='rbf')
svc.fit(Xc_train_scaled,yc_train)
pred_svc=svc.predict(Xc_test_scaled)
print("SVM",accuracy_score(yc_test,pred_svc),precision_score(yc_test,pred_svc,average='weighted',zero_division=0),recall_score(yc_test,pred_svc,average='weighted',zero_division=0),f1_score(yc_test,pred_svc,average='weighted',zero_division=0))
print(confusion_matrix(yc_test,pred_svc))
print(classification_report(yc_test,pred_svc,zero_division=0))
X_clust=df[['pollutant_min','pollutant_max','pollutant_avg']].dropna()
scaler_km=StandardScaler()
X_clust_scaled=scaler_km.fit_transform(X_clust)
kmeans=KMeans(n_clusters=3,random_state=42,n_init='auto')
clusters=kmeans.fit_predict(X_clust_scaled)
df_clust=df.loc[X_clust.index].copy()
df_clust['Cluster']=clusters
plt.scatter(df_clust['pollutant_min'],df_clust['pollutant_max'],c=df_clust['Cluster'])
plt.show()
print(df_clust.head())
plt.scatter(y_test,pred_rf)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted - Random Forest")
plt.show()
cm=confusion_matrix(yc_test,pred_log)
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues')
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
wcss=[]
for i in range(1,11):
    km=KMeans(n_clusters=i,random_state=42,n_init='auto')
    km.fit(X_clust_scaled)
    wcss.append(km.inertia_)
plt.plot(range(1,11),wcss,marker='o')
plt.title("Elbow Method for Optimal Clusters")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()
