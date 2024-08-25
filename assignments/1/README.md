# Assignment 1 Report
# Siddharth Agarwal
# 2022101062

# Task 1

Suitable plots have been generated and stored in figures folder.

Code can be run through plot.py as it will generate only 1 plot at a time.

## Scatter plots
All scattler plots have markers to indicate which genre the point belongs to. This helps in identifying outliers.

The plots of "loudness" vs "danceability", "valence" vs "tempo" and "popularity" vs "duration_ms" have been generated. The plots show the relationship between the variables.
![scatter_plots](./figures/scatter_plot_danceability_loudness.png)
![scatter_plots](./figures/scatter_plot_valence_tempo.png)
![scatter_plots](./figures/scatter_plot_popularity_duration.png)

## Box plots and Violin plots
Requirement of the assignment was for 3 different types of plots. 
Box plots and Violin plots have been generated for each feature (non numberical) in the dataset. 

The plots show the distribution of the features and helps in identifying skewed data.

For example, looking at the violin plot of liveness we can see that the data is skewed towards 0, whereas the data for valence is more evenly distributed.

![box_violin_plots](./figures/normalised_box_violin_plot.png)

## Heirarchy

While a complete heirarchy of importance between features is difficult to determine, the plots help us identify useless features like mode, which only has two values, or time_signature or key, which has few distinct values.

## Observations

There is no track with time_signature = 2.

## Outliers

1. On the scatter plot of "loudness" vs "danceability", it is clearly visible that the outliers for loudness = 0 all have the same marker correspondnig to "sleep" genre. It can also be seen that the genre with least loudness is the "sleep"

2.  On the scatter plot of "valence" vs "tempo", it is clearly visible that the outliers majorly have the same marker correspondnig to "sleep" genre.  It can also be seen that the genre with least acousticness is the "sleep"

3. On the scatter plot of "popularity" cs "duration_ms", it is  visible that there exists outlier with very high duration. This track has the marker correspondnig to "guitar" genre.


# Task 2

Class takes distance metric and features as input.

# Task 3

## 3.1

### Best k = 40 , metric = manhattan which gave accuracy of 0.28654891304347824

## 3.2


## Top 10  k, metric pairs with corresponding accuracy

| k  | Metric    | Accuracy      |
|----|-----------|---------------|
| 40 | manhattan | 0.2865        |
| 70 | manhattan | 0.2864        |
| 25 | manhattan | 0.2856        |
| 50 | manhattan | 0.2855        |
| 35 | manhattan | 0.2848        |
| 30 | manhattan | 0.2817        |
| 100| manhattan | 0.2815        |
| 15 | manhattan | 0.2788        |
| 20 | manhattan | 0.2760        |
| 10 | manhattan | 0.2689        |

## 3.3

![k_distance_accuracy](./figures/k_distance_accuracy.png)


## 3.4

More data columns need not necessarily lead to better accuracy. 
In this case, the features like "mode" and "time_signature" reduce the accuracy of the model upto 24% since they are not useful in determining the genre of the track.

## 2.5.1

All code is vectorised in current implementation.
During early stages of the project , implementation was based on knn_naive.py which was not vectorised.
Since i have not used it since after I wrote vectorisation, the code is redundant and will not work with current directory structure.

Running it took about 5 minutes for 1000 rows.

Now my code is optimised due to vectorisation due to all operations being done using inbuilt numpy functions which are vectorised in the backend.

It is variable and so I am unsure how to provide exact time taken.

The time taken by the code is printed once the code execution has finished.

It takes around 20 seconds to run of spotify.csv (without metric and hypertuning).

## Task 2.6

The code is able to predict the genre of a track with an accuracy of 0.22850877192982455 (varying)
using k=40 and manhattan distance metric.

The reason for the accuracy drop is that we had performed hypertuning for a different dataset.

It is also possible that dropping duplicates reusulted in train data being different from test data.


# Linear Regression

## Task 3.1.1

![linear_regression](./figures/fit_line_lr.png)

| Metric            | Value      |
|-------------------|------------|
| Converged in      | 703 iterations       |
| MSE               | 0.1923     |
| Variance          | 0.7255     |
| Standard Deviation| 0.8518     |


## Task 3.1.2

![linear_regression](./figures/k_fit_regression.png)

### Best k = 18,19 (depends on split)
## Note:
Since the k varies (usually from 17-20), parameters cannot be saved, as they are split dependent.

## Task 3.1.3 

## k = 1
![linear_regression](./figures/epochs/epoch_1.gif)

## k = 2
![linear_regression](./figures/epochs/epoch_2.gif)

## k = 5
![linear_regression](./figures/epochs/epoch_5.gif)

## k = 10
![linear_regression](./figures/epochs/epoch_10.gif)

## k = 20
![linear_regression](./figures/epochs/epoch_20.gif)

### Note:
Since the gifs have been created once, their code has been commented out.

<br>

## Task 3.2

## Without Regularisation


![regularisation](./figures/fit_20_wo_regularisation.png)

| Metric            | Value      |
|-------------------|------------|
| MSE               | 0.01239428     |
| Variance          | 0.11231279     |
| Standard Deviation| 0.33513100     |


## L1 Regularisation


![regularisation](./figures/l1_regularisation.png)

| Metric            | Value      |
|-------------------|------------|
| MSE               | 0.01237760     |
| Variance          | 0.11231396     |
| Standard Deviation| 0.33513275     |


## L2 Regularisation

![regularisation](./figures/regularisation.png)

| Metric            | Value      |
|-------------------|------------|
| MSE               | 0.01239410     |
| Variance          | 0.11221622     |
| Standard Deviation| 0.33498689     |

## Observations about Regularisation

Regularisation helps in reducing the mean squared error and variance of the model. It also helps in reducing the standard deviation of the model.
It introduces a penalty term which helps in reducing the overfitting of the model.

Thus, for high values of k, example k=20, regularisation helps in reducing the performance of the model.
As is generally observed, performing regularisation does not reduce the MSE by much, and there is virtually no difference between the graphs.

This is because, the test data has been sampled from the dataset itself, and thus, both test and train data have almost same distribution.


<br>
<br>

# Resources:

used Chatgpt to plot boxplot and violing plot in same figure (individual code was written by me)
https://chatgpt.com/share/52898c1a-fec0-4d6b-b52d-a0ff7738f85a

used ChatGpt to fill in all markers in the markers dictionary:
https://chatgpt.com/share/be7d5f47-9ea5-463b-be0d-40fe3c07d23b

Rainbow CSV extension has been used to query different columns in the csv file to identify patterns.

https://pythonspeed.com/articles/pandas-read-csv-fast/

https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.scatter.html

used ChatGpt to write code for mplcursors to identify genres of points:
https://chatgpt.com/share/acfc654b-0ec6-45fe-9259-23d70da960e8
Below is the code for mplcursors:
```python
cursor = mplcursors.cursor(scatter_points, hover=True)
cursor.connect("add", lambda sel: sel.annotation.set_text(f"Genre: {sel.artist.get_label()}"))
```

Implemetation of heat map:
https://www.kaggle.com/code/prashant111/knn-classifier-tutorial

Dropping duplicates:
https://www.geeksforgeeks.org/python-pandas-dataframe-drop_duplicates/

Used Chatgpt to convert artist string to categorical values:
https://chatgpt.com/share/97259a21-919a-444b-8c8c-b273ffea5f03
```python
# Convert artists to categorical data
df['artist_id'] = df['artists'].astype('category').cat.codes*10
```

Spliiting data for knn:
https://www.tutorialspoint.com/divide-a-dataframe-in-a-ratio#:~:text=DataFrame.-,sample(),for%20the%20random%20number%20generator.

Spliiting data for linear regression:
https://numpy.org/doc/stable/reference/generated/numpy.split.html

Confusion matrix generated by ChatGpt:
https://chatgpt.com/share/6d65c361-67ac-41f1-a9b1-20efea9a46b5

def compute_macro_precision() generated by ChatGpt:
https://chatgpt.com/share/fe31bc92-8297-4125-b7f4-2f51b847447a

cosine distance generated by ChatGpt:
https://chatgpt.com/share/3e01c7af-9a25-4d44-8641-b2d39c716a4d

function to plot bar graph of k_distance_accuracy generated by ChatGpt:
https://chatgpt.com/share/3af7df49-0dc3-4d73-9094-01e90628f8d4

below code generated by copilot to plot linear regression:
```python
x = df["x"].values.reshape(-1, 1)
y = df["y"].values
poly = PolynomialFeatures(degree=20)
x_poly = poly.fit_transform(x)

reg = LinearRegression().fit(x_poly, y)

x_range = np.linspace(min(x), max(x), 1000).reshape(-1, 1)
x_poly_range = poly.transform(x_range)
y_pred_range = reg.predict(x_poly_range)

plt.scatter(x, y, alpha=0.2, label='Data')
plt.plot(x_range, y_pred_range, color='red', label='Polynomial Fit (degree 20)')
plt.legend()
plt.show()
```

Copilot was used in the assignment, and major places have been commented with declaration of usage.

ChatGpt was used to generate gifs
https://chatgpt.com/share/3453556c-4960-478a-b400-1660b11e22e4

used Copilot to make tables in README.md
