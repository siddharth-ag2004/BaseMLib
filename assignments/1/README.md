# Assignment 1 Report

# Outliers

1. On the scatter plot of "loudness" vs "danceability", it is clearly visible that the outliers for loudness = 0 all have the same marker correspondnig to "sleep" genre. It can also be seen that the genre with least loudness is the "sleep"

2.  On the scatter plot of "valence" vs "tempo", it is clearly visible that the outliers majorly have the same marker correspondnig to "sleep" genre.  It can also be seen that the genre with least acousticness is the "sleep"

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