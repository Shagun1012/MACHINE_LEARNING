# k means clustering
# K-means clustering is a popular unsupervised machine learning algorithm 
# used to group unlabelled data into K distinct clusters. It iteratively assigns
# data points to the nearest cluster centroid (the mathematical mean
# of all points in that cluster) to minimize the variance within each cluster.
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
data = pd.read_csv('Mall_Customers.csv')
features = data.iloc[:, [3, 4]].values  # Using Annual Income and Spending Score
print(features)
# weighted cluster sum of squares wcss
#wcss code
wcss_list=[]
for i in range(1,11):
    kmeans=KMeans(n_clusters=i,init='k-means++',random_state=0)
    kmeans.fit(features)
    wcss_list.append(kmeans.inertia_) #kmeans.inertia gives centroid
plt.plot(range(1,11),wcss_list)
plt.show()
kmeans=KMeans(n_clusters=5,init='k-means++',random_state=0)
ypred=kmeans.fit_predict(features)
plt.scatter(features[:, 0], features[:, 1])
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('K-Means Clustering')
plt.show()

# db based
