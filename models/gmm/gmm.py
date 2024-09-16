import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal

class GMM:
    def __init__(self, k, x, y):
        self.x = x
        print(self.x.shape)
        self.y = y
        self.k = k
        self.n_samples, self.n_features = x.shape

    def assign_parameters(self):
        self.weights = np.ones(self.k) / self.k
        # self.weights = np.random.rand(self.k)
        # self.weights /= np.sum(self.weights)
        self.means = self.x[np.random.choice(self.n_samples, self.k, replace=False)]
        # print(self.weights)
        self.covariances = np.array([np.eye(self.n_features) for _ in range(self.k)])

    def e_step(self):
        self.gamma = np.zeros((self.n_samples, self.k))
        for i in range(self.k):
            self.gamma[:, i] = self.weights[i] * multivariate_normal.pdf(self.x, mean=self.means[i], cov=self.covariances[i])

        self.gamma = np.clip(self.gamma, 1e-10, None)
        self.gamma /= np.sum(self.gamma, axis=1, keepdims=True)


    def m_step(self):
        # print(self.weights)
        Nk = np.sum(self.gamma, axis=0)
        self.weights = Nk / self.n_samples
        # print(self.weights)
        self.means = np.dot(self.gamma.T, self.x) / Nk[:, np.newaxis]
        self.covariances = np.zeros((self.k, self.n_features, self.n_features))
        for i in range(self.k):
            self.covariances[i] = np.dot(self.gamma[:, i] * (self.x - self.means[i]).T, self.x - self.means[i]) / Nk[i]
            self.covariances[i] += np.eye(self.n_features) * 1e-2  # Regularization

    def getMembership(self):
        return self.gamma

    def getParams(self):
        print("FINAL")
        # print(self.weights)
        return self.weights, self.means, self.covariances

    def fit(self):
        self.assign_parameters()
        prev_log_likelihood = -np.inf
        for _ in range(10):
            self.e_step()
            self.m_step()
            curr_log_likelihood = self.getLikelihood()
            print(curr_log_likelihood)
            if np.abs(curr_log_likelihood - prev_log_likelihood) < 1e-8:
                print("Converged")
                break
            prev_log_likelihood = curr_log_likelihood


    def getLikelihood(self):
        likelihood = 0
        for i in range(self.k):
            likelihood += self.weights[i]*multivariate_normal.pdf(self.x, mean=self.means[i], cov=self.covariances[i])

        log_likelihood = np.log(likelihood)
        # print(log_likelihood)
        return np.sum(log_likelihood)

    def AIC(self):
        p = self.k + self.k* self.n_features + self.k *self.n_features * (self.n_features+ 1)/ 2    
        return 2*p -2*self.getLikelihood()
    
    def BIC(self):
        p = (self.k - 1) + self.k * self.n_features + self.k * (self.n_features * (self.n_features + 1) / 2)
        return p*np.log(self.n_samples) - 2* self.getLikelihood()

df = pd.read_feather("../../data/word-embeddings.feather", use_threads=True)
df['vit'] = df['vit'].apply(np.array)

x = np.vstack(df['vit'].values)
y = df['words'].values

# df = pd.read_csv("../../data/data.csv")

# x = df[['x', 'y']].values
# y = df['color'].values



gmm = GMM(3, x, y)
gmm.fit()
# print(gmm.getParams())
# gmm.getParams()
weights, means, covariances = gmm.getParams()

# print(gmm.getMembership())
print(gmm.getLikelihood())

plt.figure(figsize=(10, 8))
plt.scatter(x[:, 0], x[:, 1], c=np.argmax(gmm.getMembership(), axis=1))
# plt.scatter(x[:, 2], x[:, 3], c=np.argmax(gmm.getMembership(), axis=1))
# plt.scatter(x[:, 4], x[:, 5], c=np.argmax(gmm.getMembership(), axis=1))

plt.colorbar(label='Cluster')
plt.xlabel('x')
plt.ylabel('y')
plt.title('GMM Clustering')
plt.show()

# plotAIC for k = 1 to 10

aic = []
bic = []
for k in range(1, 11):
    gmm = GMM(k, x, y)
    gmm.fit()
    # print(gmm.weights)
    aic.append(gmm.AIC())
    bic.append(gmm.BIC())

plt.plot(range(1, 11), aic)
plt.show()

plt.plot(range(1, 11), bic)
plt.show()


# do gmm from sklearn

from sklearn.mixture import GaussianMixture

gmm = GaussianMixture(n_components=160)
gmm.fit(x)
labels = gmm.predict(x)
# print likelihood
print(gmm.score(x))
# print weights of each cluster
# print(gmm.weights_)
plt.scatter(x[:, 0], x[:, 1], c=labels)
plt.show()
# print(gmm.means_)

