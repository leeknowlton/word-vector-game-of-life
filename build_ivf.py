"""Build IVF index from GloVe for word-life.
Output: /sessions/bold-amazing-franklin/mnt/Obsidian Vault/word-life/
  - centroids.json       (K centroids)
  - word_index.json      (word -> cluster_id)
  - anchors.json         (6 semantic axis anchors)
  - clusters/{id}.json   (words + vectors per cluster)
"""
import json, os, re, numpy as np
import gensim.downloader as api
from sklearn.cluster import KMeans

OUT = "/sessions/bold-amazing-franklin/mnt/Obsidian Vault/word-life"
os.makedirs(f"{OUT}/clusters", exist_ok=True)

print("loading GloVe 50d...")
model = api.load("glove-wiki-gigaword-50")

# Take top 20k by frequency (gensim orders by freq)
TOP = 20000
word_pattern = re.compile(r"^[a-z]{3,12}$")
stopwords = {"the","and","for","that","this","with","you","are","was","not","but","they","have","from","has","had","his","her","its","she","him","been","who","what","when","where","why","how","will","would","should","could","can","may","must","than","then","them","their","there","these","those","also","any","our","out","about","after","all","just","like","some","such","very","other","each","many","most","more","over","into","only","did","yet","one","two","three","four","five","six","seven","eight","nine","ten","hundred","thousand","million","billion","first","second","third","last","new","old","year","years","day","days","time","times","week","month","said","says","say","get","got","make","made","see","saw","take","took","come","came","know","knew","think","thought","good","bad","big","small","high","low","long","short","great","little","own","same","off","down","back","now","way","said","told","say","way","even","another","next","under","still","too","both","during","before","within","without"}

vocab = []
seen = set()
for i, w in enumerate(model.index_to_key):
    if len(vocab) >= TOP:
        break
    if word_pattern.match(w) and w not in stopwords and w not in seen:
        vocab.append(w)
        seen.add(w)

print(f"kept {len(vocab)} words")

vecs = np.array([model[w] for w in vocab], dtype=np.float32)

K = 128
print(f"clustering into {K} groups...")
km = KMeans(n_clusters=K, random_state=42, n_init=4, max_iter=50).fit(vecs)
centroids = km.cluster_centers_
labels = km.labels_

# Group by cluster
clusters = {i: {"words": [], "vecs": []} for i in range(K)}
word_to_cluster = {}
for w, v, lbl in zip(vocab, vecs, labels):
    clusters[int(lbl)]["words"].append(w)
    clusters[int(lbl)]["vecs"].append([round(float(x), 4) for x in v])
    word_to_cluster[w] = int(lbl)

# Write centroids
with open(f"{OUT}/centroids.json", "w") as f:
    json.dump([[round(float(x), 4) for x in c] for c in centroids], f)

# Write word->cluster index
with open(f"{OUT}/word_index.json", "w") as f:
    json.dump(word_to_cluster, f, separators=(",", ":"))

# Write each cluster
for i, data in clusters.items():
    with open(f"{OUT}/clusters/{i}.json", "w") as f:
        json.dump(data, f, separators=(",", ":"))

# Anchors for color axes
anchor_words = {
    "fire": "fire", "ice": "ice",
    "light": "light", "dark": "dark",
    "sky": "sky", "earth": "earth",
}
anchors = {}
for k, w in anchor_words.items():
    if w in model.key_to_index:
        anchors[k] = [round(float(x), 4) for x in model[w]]
with open(f"{OUT}/anchors.json", "w") as f:
    json.dump(anchors, f)

# Summary stats
sizes = [len(c["words"]) for c in clusters.values()]
print(f"clusters: min={min(sizes)} max={max(sizes)} mean={np.mean(sizes):.0f}")
print(f"centroids.json: {os.path.getsize(f'{OUT}/centroids.json')} bytes")
print(f"word_index.json: {os.path.getsize(f'{OUT}/word_index.json')} bytes")
total_cluster_size = sum(os.path.getsize(f"{OUT}/clusters/{i}.json") for i in range(K))
print(f"total clusters: {total_cluster_size} bytes ({total_cluster_size/1024/1024:.1f} MB)")
print(f"avg cluster file: {total_cluster_size // K} bytes")
print("done.")
