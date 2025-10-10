#import pandas as pd
#from tqdm import tqdm
import os
#import shutil
#import imp
import numpy as np
#import cv2 as cv
#from PIL import Image
#import matplotlib.pyplot as plt
#from tempfile import mkdtemp
import tensorflow as tf
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from scipy.spatial.distance import euclidean
#import argparse
#import random
#import time
import math
#from tensorflow.keras.optimizers import Adam
import config
import random as rn
from load_data import *
from model import *
tf.config.run_functions_eagerly(True)

tf.keras.backend.clear_session()
os.environ['PYTHONHASHSEED']=str(config.seed)
tf.random.set_seed(seed=config.seed)  # make weight initialization reproducible
np.random.seed(config.seed)
rn.seed(config.seed)

history = {'train_loss': [],'train_accuracy': [], 'val_loss': [], 'val_accuracy': [], 'test_loss': [], 'test_accuracy': []}
l_r = 1e-4

datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1./255,
    shear_range=0.2,
    zoom_range=0.2,
    rotation_range=0.3,
    horizontal_flip=True,
    vertical_flip=True)

datagen_val = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1. / 255)

datagen_test = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1. / 255)


# Model 
print('Create model')
model = get_model()
model_emb = Word2Vec.load("Node2vec/Node2vec_label/model.model")
embedding_class = np.array([model_emb.wv.get_vector(f'label_{i+1}') for i in range(50)])
print(model.summary())
print('End Create model')


if __name__ == '__main__':
    tf.keras.backend.clear_session()
    os.environ['PYTHONHASHSEED']=str(config.seed)
    tf.random.set_seed(seed=config.seed)  # make weight initialization reproducible
    np.random.seed(config.seed)
    rn.seed(config.seed)

    # Load image train
    print('Load train datas')
    data_train = train_stage(1500)
    print('End Load train datas')
    x_train = np.array([i for i, _, _, _, _, _, _ in data_train])
    y_train_split = np.array([i for _, i, _, _, _, _, _ in data_train])
    # y_train_o = np.array([i for _, _, i, _, _, _ in data_train])
    # y_train_f = np.array([i for _, _, _, i, _, _ in data_train])
    # y_train_g = np.array([i for _, _, _, _, i, _ in data_train])
    y_train = np.array([i for _, _, _, _, _, i, _ in data_train])
    y_train_n = np.array([i for _, _, _, _, _, _, i in data_train])

    # Add Knowledge
    for i, _ in enumerate(y_train):
        l = float(y_train_n[i].split('_')[1])
        y_train[i][50] = l

    # Split
    indices_train, indices_validation, y_train, y_val = train_test_split( 
    [i for i, _ in enumerate(x_train)], y_train, test_size=config.validation_split, stratify=y_train_split, random_state=config.seed)

    x_val = []
    for i in indices_validation:
        x_val.append(x_train[i])
    x_val = np.array(x_val)
    print(f'x_val {x_val.shape}')

    x_train_ = []
    for i in indices_train:
        x_train_.append(x_train[i])
    x_train = np.array(x_train_)
    print(f'x_train {x_train.shape}')

    # Load image test
    print('Load test datas')
    data_test = test_stage(1389)
    print('End Load test datas')
    x_test = np.array([i for i, _, _, _, _, _, _ in data_test])
    y_test = np.array([i for _, i, _, _, _, _, _ in data_test])
    # y_test_o = np.array([i for _, _, i, _, _, _ in data_test])
    # y_test_f = np.array([i for _, _, _, i, _, _ in data_test])
    # y_test_g = np.array([i for _, _, _, _, i, _ in data_test])
    # Y_test = np.array([i for _, _, _, _, _, i, _ in data_test])
    # y_test_n = np.array([i for _, _, _, _, _, _, i in data_test])
    print(f'x_test {x_test.shape}')

    # Preprocessing
    np.random.shuffle(data_train)

    # define loss and optimizer
    loss_object = tf.keras.losses.CategoricalCrossentropy()
    optimizer = tf.keras.optimizers.Adam(learning_rate=l_r)

    train_loss = tf.keras.metrics.Mean(name='train_loss')
    train_accuracy = tf.keras.metrics.CategoricalAccuracy(name='train_accuracy')

    valid_loss = tf.keras.metrics.Mean(name='valid_loss')
    valid_accuracy = tf.keras.metrics.CategoricalAccuracy(name='valid_accuracy')

    test_loss = tf.keras.metrics.Mean(name='test_loss')
    test_accuracy = tf.keras.metrics.CategoricalAccuracy(name='test_accuracy')
  

    def dissimilarity(image, emb_c, y_true):
        dis_1 = np.exp((-euclidean(image, emb_c)**2)/10)
        dis_2 = np.exp((-euclidean(image, y_true)**2)/10)
        
        return np.abs(dis_1 - dis_2)


    def cross_entropy(y_true, y_pred, embeds):

        loss = loss_object(y_true, y_pred)

        if embeds is not None:
            #dis_s = dissimilarity(embeds, embedding_class, y_true, y_pred.numpy())

            dis_s = y_pred.numpy().copy()
            for i in range(y_true.shape[0]):
                for j in range(y_true.shape[1]):
                    k = tf.argmax(y_pred.numpy()[i]) # True Label for ieme image
                    dis_s[i][j] = dissimilarity(embeds[i], embedding_class[j], embedding_class[k])

            dis_s = tf.math.multiply(y_pred, 1 + dis_s)
            dis_s = tf.reduce_mean(dis_s, axis=1)

            coss = tf.math.reduce_sum(y_pred, axis=(1)) # (32) of 1
            #print(loss, end='\r')
            loss_knowledge = tf.math.multiply(coss, dis_s)
            return loss + loss_knowledge

        return loss


    @tf.function
    def train_step(images, labels, embeds):
        with tf.GradientTape() as tape:
            predictions = model(images)
            loss = cross_entropy(y_true=labels, y_pred=predictions, embeds=embeds) 

            gradients = tape.gradient(loss, model.trainable_variables)
            #optimizer.apply_gradients(grads_and_vars=zip(gradients, model.trainable_variables))
            optimizer.apply_gradients([
                (grad, var)
                for (grad, var) in zip(gradients, model.trainable_variables)
                if grad is not None
            ])

        train_loss(loss)
        train_accuracy(labels, predictions)

    
    @tf.function
    def valid_step(images, labels, embeds):
        predictions = model(images, training=False)
        v_loss = cross_entropy(y_true=labels, y_pred=predictions, embeds=embeds)

        valid_loss(v_loss)
        valid_accuracy(labels, predictions)


    @tf.function
    def test_step(images, labels, embeds):
        predictions = model(images, training=False)
        t_loss = cross_entropy(y_true=labels, y_pred=predictions, embeds=embeds)

        test_loss(t_loss)
        test_accuracy(labels, predictions)


    def generate_data_generator(gen, X, Y, b):
        gen1 = gen.flow(X, Y, batch_size=b)
        while True:
            X, y1 = gen1.next()
            y = y1[:, :50]

            embeds = []
            for i in range(y1.shape[0]):
                embeds.append(model_emb.wv.get_vector(f'image_{int(y1[i][50])}'))
            
            yield X, [y, np.array(embeds)]


    best_acc = 0.0
    epoch_best_model = 0

    for epoch in range(config.EPOCHS):
        train_loss.reset_states()
        train_accuracy.reset_states()

        valid_loss.reset_states()
        valid_accuracy.reset_states()

        test_loss.reset_states()
        test_accuracy.reset_states()

        if epoch < 20:
            l_r = 1e-4
        elif epoch < 30:
            l_r = 1e-5
        elif epoch < 45:
            l_r = 1e-6
        else:
            l_r = l_r * tf.math.exp(-0.1)
        optimizer.lr.assign(l_r)

        nb_step = math.ceil(len(x_train) / config.BATCH_SIZE)

        for step, (images, [labels, embeddings]) in enumerate(generate_data_generator(datagen, x_train, y_train, config.BATCH_SIZE)):

            train_step(images, labels, embeddings)

            print(f"---------- Epoch: {epoch + 1}/{config.EPOCHS} - step: {step+1}/{nb_step} - Accuracy: {train_accuracy.result():.4f} - Loss: {train_loss.result():.4f} - LR: {optimizer.lr.numpy()}", end="\r")

            if step+1 == nb_step:
                break

        nb_step = math.ceil(len(x_val) / 8)

        for step, (images, [labels, embeddings]) in enumerate(generate_data_generator(datagen_val, x_val, y_val, 8)):
            valid_step(images, labels, None)
            if step+1 == nb_step:
                break

        nb_step = math.ceil(len(x_test) / config.BATCH_SIZE)

        for step, (images, labels) in enumerate(datagen_test.flow(x_test, y_test, batch_size=config.BATCH_SIZE)):
            test_step(images, labels, None)
            if step+1 == nb_step:
                break

        print(f"-- Epoch: {epoch + 1}/{config.EPOCHS} - Accuracy: {train_accuracy.result():.4f} - Loss: {train_loss.result():.4f} - Val_Accuracy: {valid_accuracy.result():.4f} - Val_Loss: {valid_loss.result():.4f} - Test_Accuracy: {test_accuracy.result():.4f} - LR: {optimizer.lr.numpy()}")

        history['train_loss'].append(train_loss.result().numpy())
        history['train_accuracy'].append(train_accuracy.result().numpy())
        history['val_loss'].append(valid_loss.result().numpy())
        history['val_accuracy'].append(valid_accuracy.result().numpy())
        history['test_loss'].append(test_loss.result().numpy())
        history['test_accuracy'].append(test_accuracy.result().numpy())

        data_h = pd.DataFrame.from_dict(history)

        data_h.to_csv('history_k3"_2.csv', index=False)