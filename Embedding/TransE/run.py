from ampligraph.datasets import load_from_csv
import numpy as np
from ampligraph.datasets import load_wn18
from ampligraph.latent_features import ScoringBasedEmbeddingModel
from ampligraph.evaluation import mrr_score, hits_at_n_score
from ampligraph.latent_features.loss_functions import get as get_loss
from ampligraph.latent_features.regularizers import get as get_regularizer
import tensorflow as tf

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.svm import SVR, SVC
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV

import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from scipy.spatial import distance
import pandas as pd
import seaborn as sns

from sklearn.cluster import kmeans_plusplus, KMeans
from sklearn.metrics.cluster import adjusted_rand_score
from scipy import stats

def normalised_kendall_tau_distance(values1, values2):
    """Compute the Kendall tau distance."""
    n = len(values1)
    assert len(values2) == n, "Both lists have to be of equal length"
    i, j = np.meshgrid(np.arange(n), np.arange(n))
    a = np.argsort(values1)
    b = np.argsort(values2)
    ndisordered = np.logical_or(np.logical_and(a[i] < a[j], b[i] > b[j]), np.logical_and(a[i] > a[j], b[i] < b[j])).sum()
    return ndisordered / (n * (n - 1))

def read_node_label(file_path, skip_head=False):
    X, y = [], []
    with open(file_path, "r") as f:
        if skip_head:
            f.readline()
        for line in f.readlines():
            tmp = line.strip().split(" ")
            X.append(tmp[0])
            y.append(tmp[1:])
    return X, y


def plot_embeddings(embeddings, X, y, x_number):

    selected_class = []
    for node in X:
        if 'label' in node:
            selected_class.append(node.split('_')[1])

    embed_list = embeddings[:x_number]
    label_list = embeddings[x_number:]

    concat = np.concatenate((embed_list, label_list), axis=0)
    #print(concat.shape)
    tsne = TSNE(n_components=2, random_state=7, perplexity=15)
    node_tsned = tsne.fit_transform(concat, y)
    #print(node_tsned.shape)

    class_2d = node_tsned[embed_list.shape[0]:]
    image_2d = node_tsned[:embed_list.shape[0]]
    print(class_2d.shape)
    print(image_2d.shape)
    y = [int(a[0]) for a in y]

    plot_df = pd.DataFrame({"image": X[:embed_list.shape[0]], "embedding1": image_2d[:, 0], "embedding2": image_2d[:, 1], "Class": y[:embed_list.shape[0]]})

    plt.figure(figsize=(12, 12))
    #plt.title("Nodes embeddings ({})".format(type_).capitalize())
    # plt.ylim(-0.2, 0.2)
    #plt.xlim(-6, 6)
    print(plot_df)
    ax = sns.scatterplot(data=plot_df, x="embedding1", y="embedding2", hue='Class', palette="deep", legend=False)

    for i, _ in enumerate(class_2d):
        x = class_2d[i][0]
        y = class_2d[i][1]
        text = f'C_{selected_class[i]}'
        plt.scatter(x, y, marker="x", color='red')
        plt.text(x+.05, y+.05, text, fontsize=14, color="red")
    plt.savefig('anael')
    plt.show()


#root = './data/caltech/'
root = './data/caltech_mini'

dataset = load_from_csv(root, 'edgelist.csv', sep='\t')

print(dataset[:10])

X = {}
X['train'], X['valid'], X['test'] = dataset, dataset, dataset

# Initialize a ComplEx neural embedding model: the embedding size is k,
# eta specifies the number of corruptions to generate per each positive,
# scoring_type determines the scoring function of the embedding model.
model = ScoringBasedEmbeddingModel(k=512,
                                   eta=30,
                                   scoring_type='TransE')

# Optimizer, loss and regularizer definition
optim = tf.keras.optimizers.Adam(learning_rate=1e-3)
loss = get_loss('pairwise', {'margin': 0.5})
regularizer = get_regularizer('LP', {'p': 2, 'lambda': 1e-5})

# Compilation of the model
model.compile(optimizer=optim, loss=loss, entity_relation_regularizer=regularizer)

# For evaluation, we can use a filter which would be used to filter out
# positives statements created by the corruption procedure.
# Here we define the filter set by concatenating all the positives
filter = {'test' : np.concatenate((X['train'], X['valid'], X['test']))}

# Early Stopping callback
checkpoint = tf.keras.callbacks.EarlyStopping(
    monitor='val_{}'.format('hits10'),
    min_delta=0,
    patience=5,
    verbose=1,
    mode='max',
    restore_best_weights=True
)

# Fit the model on training and validation set
model.fit(X['train'],
          batch_size=int(X['train'].shape[0] / 10),
          epochs=200,                    # Number of training epochs
          validation_freq=20,           # Epochs between successive validation
          validation_burn_in=600,       # Epoch to start validation
          validation_data=X['valid'],   # Validation data
          validation_filter=filter,     # Filter positives from validation corruptions
          callbacks=[checkpoint],       # Early stopping callback (more from tf.keras.callbacks are supported)
          verbose=True                  # Enable stdout messages
          )


# Run the evaluation procedure on the test set (with filtering)
# To disable filtering: use_filter=None
# Usually, we corrupt subject and object sides separately and compute ranks
#ranks = model.evaluate(X['test'],
#                       use_filter=filter,
#                       corrupt_side='s,o')

# compute and print metrics:
#mrr = mrr_score(ranks)
#hits_10 = hits_at_n_score(ranks, n=10)
#print("MRR: %f, Hits@10: %f" % (mrr, hits_10))
# Output: MRR: 0.884418, Hits@10: 0.935500


#embeddings = model.get_embeddings(['label_142','label_143'], embedding_type='e')
#print(embeddings)

X, y = read_node_label(root + 'labels_.csv')
    
#model = MultiClassifier(embeddings, LogisticRegression())
#model.evaluate_hold_out(X, y)

y_ = []
for i, _ in enumerate(y):
    y_.append(int(y[i][0])-1)

embeddings = model.get_embeddings(X)
x_number = len(embeddings)
X = embeddings

y = np.array(y_)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

print(f'x_train:{X_train.shape} y_train:{y_train.shape} x_test:{X_test.shape} y_test:{y_test.shape}')
preprocessor = StandardScaler()
model_svm= make_pipeline(preprocessor, SVC())
params = {'svc__decision_function_shape': ['ovo', 'ovr'],
        'svc__gamma': ['auto', 'scale']}

grid = GridSearchCV(model_svm, params, cv=5)
grid.fit(X_train, y_train)
print(grid.score(X_test, y_test))
print('---------------------------------------')


n_clust = 10
km = KMeans(n_clusters=n_clust)
km.fit(X)
clusters = km.predict(X)
print('ARI = ', adjusted_rand_score(y, clusters))
print('---------------------------------------')


ordres = np.load(root + 'ground_thruth.npy', allow_pickle=True)
L, yl = read_node_label(root + 'labels__.csv')
X_classes = np.array(model.get_embeddings(L))
selected_class = [y_[0] for y_ in yl]
    
ordres_embed = []
for c_, c_first in enumerate(selected_class):
    dists = []
    for c, c_second in enumerate(selected_class):
        dists.append(distance.euclidean(X_classes[c_], X_classes[c]))

    ordre = [f'C_{c_first}']
    for i in np.argsort(dists):
        if i != c_:
            ordre.append(f'C_{selected_class[i]}')
    ordres_embed.append(ordre)

ordres_embed = np.array(ordres_embed, dtype=object)

distances_total = 0.0
for i in range(len(selected_class)):
    distances_total += normalised_kendall_tau_distance(ordres[i], ordres_embed[i])

print('K = ', distances_total / len(selected_class))
print('---------------------------------------')



L, yl = read_node_label(root + 'labels__.csv')
L = embeddings
tot = 0
tru = 0
yl_ = []
for i, _ in enumerate(yl):
    yl_.append(int(yl[i][0])-1)
yl = np.array(yl_)
for i, x in zip(y, X):
    ind = -1
    old_dist = 100000000000
    for j, l in zip(yl, L):
        if distance.euclidean(x, l) < old_dist:
            ind = j
            old_dist = distance.euclidean(x, l)
    tot += 1
    if i == ind:
        tru += 1

print(f'Total : {tot}, True : {tru}, Accuracy : {tru/tot*100}')

print('---------------------------------------')
X, y = read_node_label(root + 'labels.csv')
embeddings = model.get_embeddings(X, embedding_type='e')
plot_embeddings(embeddings, X, y, x_number)