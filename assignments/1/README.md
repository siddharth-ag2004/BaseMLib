# Assignment 1 Report

# Observations

There is no track with time_signature = 2.

# Outliers

1. On the scatter plot of "loudness" vs "danceability", it is clearly visible that the outliers for loudness = 0 all have the same marker correspondnig to "sleep" genre. It can also be seen that the genre with least loudness is the "sleep"

2.  On the scatter plot of "valence" vs "tempo", it is clearly visible that the outliers majorly have the same marker correspondnig to "sleep" genre.  It can also be seen that the genre with least acousticness is the "sleep"

3. On the scatter plot of "popularity" cs "duration_ms", it is  visible that there exists outlier with very high duration. This track has the marker correspondnig to "guitar" genre.

# Heirarchy



# Resources:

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
