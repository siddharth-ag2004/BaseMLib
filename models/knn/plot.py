import csv
import pandas as pd
import time
import matplotlib.pyplot as plt
import mplcursors

start = time.time()

df = pd.read_csv("../../data/external/spotify-2/test.csv", engine="pyarrow")

markers = {
    genre: marker
    for genre, marker in zip(
        df["track_genre"].unique(),
        [
            "o", "s", "^", "D", "v", "<", ">", "p", "*", "+", "x", "X", "P", "d", "|", "_",
            "h", "H", ",", "1", "2", "3", "4", "8", "$A$", "$B$", "$C$", "$D$", "$E$", "$F$", 
            "$G$", "$H$", "$I$", "$J$", "$K$", "$L$", "$M$", "$N$", "$O$", "$P$", "$Q$", "$R$", 
            "$S$", "$T$", "$U$", "$V$", "$W$", "$X$", "$Y$", "$Z$", "$a$", "$b$", "$c$", "$d$",
            "$e$", "$f$", "$g$", "$h$", "$i$", "$j$", "$k$", "$l$", "$m$", "$n$", "$o$", "$p$",
            "$q$", "$r$", "$s$", "$t$", "$u$", "$v$", "$w$", "$x$", "$y$", "$z$",
            "$a1$", "$a2$", "$a3$", "$a4$", "$a5$", "$a6$", "$a7$", "$a8$", "$a9$",
            "$a10$", "$a11$", "$a12$", "$a13$", "$a14$", "$a15$", "$a16$", "$a17$", "$a18$", "$a19$",
            "$a20$", "$a21$", "$a22$", "$a23$", "$a24$", "$a25$", "$a26$", "$a27$", "$a28$", "$a29$",
            "$a30$", "$a31$", "$a32$", "$a33$", "$a34$", "$a35$", "$a36$", "$a37$", "$a38$", "$a39$",
            "$a40$", "$a41$", "$a42$", "$a43$", "$a44$", "$a45$", "$a46$", "$a47$", "$a48$", "$a49$",
            "$a50$", "$a51$", "$a52$", "$a53$", "$a54$", "$a55$", "$a56$", "$a57$", "$a58$", "$a59$",
            "$a60$", "$a61$", "$a62$", "$a63$", "$a64$", "$a65$", "$a66$", "$a67$", "$a68$", "$a69$",
            "$a70$", "$a71$", "$a72$", "$a73$", "$a74$", "$a75$", "$a76$", "$a77$", "$a78$", "$a79$",
            "$a80$", "$a81$", "$a82$", "$a83$", "$a84$", "$a85$", "$a86$", "$a87$", "$a88$", "$a89$",
            "$a90$", "$a91$", "$a92$", "$a93$", "$a94$", "$a95$", "$a96$", "$a97$", "$a98$", "$a99$",
            "$a100$", "$a101$", "$a102$", "$a103$", "$a104$", "$a105$", "$a106$", "$a107$", "$a108$", "$a109$",
        ],
    )
}
df["marker"] = df["track_genre"].map(markers)

# First scatter plot: Danceability vs Loudness
plt.figure(figsize=(10, 8))
scatter_points = []

for genre, marker in markers.items():
    subset = df[df["track_genre"] == genre]
    sc = plt.scatter(
        subset["danceability"],
        subset["loudness"],
        marker=marker,
        label=genre,
        alpha=0.7,
    )
    scatter_points.append(sc)

plt.xticks(rotation=45)
plt.yticks(rotation=45)
plt.xlabel("Danceability")
plt.ylabel("Loudness")
plt.title("Scatter Plot of Danceability vs Loudness by Genre")

# Add mplcursors for hover functionality
cursor = mplcursors.cursor(scatter_points, hover=True)
cursor.connect("add", lambda sel: sel.annotation.set_text(f"Genre: {sel.artist.get_label()}"))

plt.show()

# # Second scatter plot: Acousticness vs Valence
# plt.figure(figsize=(10, 8))
# scatter_points = []

# for genre, marker in markers.items():
#     subset = df[df["track_genre"] == genre]
#     sc = plt.scatter(
#         # subset["tempo"],
#         # subset["valence"],
#         subset["popularity"],
#         subset["speechiness"],
#         marker=marker,
#         label=genre,
#         alpha=0.7,
#     )
#     scatter_points.append(sc)

# plt.xticks(rotation=45)
# plt.yticks(rotation=45)
# plt.xlabel("Acousticness")
# plt.ylabel("Valence")
# plt.title("Scatter Plot of Acousticness vs Valence by Genre")

# # Add mplcursors for hover functionality
# cursor = mplcursors.cursor(scatter_points, hover=True)
# cursor.connect("add", lambda sel: sel.annotation.set_text(f"Genre: {sel.artist.get_label()}"))

# plt.show()

end = time.time()
print("Time taken: ", end - start)
