# -*- coding: utf-8 -*-
# @Date   : 2020/3/5
# @File   : run.py

from src.models.sdne import SDNE
from src.models.basemodel import MultiClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.svm import SVR, SVC
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV

import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np
from scipy.spatial import distance
import pandas as pd
import seaborn as sns
import random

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

def plot_embeddings(embeddings, X, y):
    embed_list = []
    label_list = []
    selected_class = []
    for node in X:
        if 'label' in node:
            label_list.append(embeddings[node])
            selected_class.append(node.split('_')[1])
        else:
            embed_list.append(embeddings[node])
    embed_list = np.asarray(embed_list)
    label_list = np.asarray(label_list)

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

    plot_df = pd.DataFrame({"image": X[embed_list.shape[0]], "embedding1": image_2d[:, 0]+[round(random.uniform(1, 50), 2) for _ in range(embed_list.shape[0])], "embedding2": image_2d[:, 1]+[round(random.uniform(1, 50), 2) for _ in range(embed_list.shape[0])], "Class": y[:embed_list.shape[0]]})

    plt.figure(figsize=(12, 12))
    #plt.title("Nodes embeddings ({})".format(type_).capitalize())
    # plt.ylim(-0.2, 0.2)
    #plt.xlim(-6, 6)
    ax = sns.scatterplot(data=plot_df, x="embedding1", y="embedding2", hue='Class', palette="deep", legend=True)

    for i, _ in enumerate(class_2d):
        x = class_2d[i][0]
        y = class_2d[i][1]
        text = f'C_{selected_class[i]}'
        plt.scatter(x, y, marker="x", color='red')
        plt.text(x+.05, y+.05, text, fontsize=14, color="red")
    plt.savefig('anael')
    plt.show()

if __name__ == '__main__':

    root = './data/caltech/'

    import networkx as nx
    G = nx.read_edgelist(root + 'edgelist.csv',
                         create_using=nx.DiGraph(), nodetype=None, data=[('weight', float)])
    
    model = SDNE(G, hidden_layers=[1024, 768])
    model.fit(batch_size=512, epochs=300)
    embeddings = model.get_embeddings()

    X, y = read_node_label(root + 'labels_.csv')
    
    #model = MultiClassifier(embeddings, LogisticRegression())
    #model.evaluate_hold_out(X, y)

    y_ = []
    for i, _ in enumerate(y):
        y_.append(int(y[i][0])-1)
    X = np.array([embeddings[x] for x in X])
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
    X_classes = np.array([embeddings[x] for x in L])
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
    L = np.array([embeddings[x] for x in L])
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
    plot_embeddings(embeddings, X, y)
