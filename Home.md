```
import os
import ast
import datetime as dt
import matplotlib.pyplot as plt

plt.rcParams['figure.figsize'] = [16, 10]
plt.rcParams['font.size'] = 14
import cv2
import pandas as pd
import numpy as np
import random
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.metrics import categorical_accuracy, top_k_categorical_accuracy, categorical_crossentropy
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import MobileNet
from tensorflow.keras.applications.mobilenet import preprocess_input

start = dt.datetime.now()

from options import Options

opt = Options()
args = opt.parse()

print(args)

DP_DIR = args.dp_dir
INPUT_DIR = args.input_dir

NCSVS = args.num_csv
NCATS = args.num_class
np.random.seed(seed=args.random_seed)
tf.set_random_seed(seed=args.random_seed)


def f2cat(filename: str) -> str:
    return filename.split('.')[0]


def list_all_categories() -> list:
    files = os.listdir(os.path.join(INPUT_DIR, 'train_simplified'))
    return sorted([f2cat(f) for f in files], key=str.lower)


def apk(actual, predicted, k=3):
    """
    Source: https://github.com/benhamner/Metrics/blob/master/Python/ml_metrics/average_precision.py
    """
    if len(predicted) > k:
        predicted = predicted[:k]
    score = 0.
    num_hits = 0.
    for i, p in enumerate(predicted):
        if p in actual and p not in predicted[:i]:
            num_hits += 1.
            score += num_hits / (i + 1.)
    if not actual:
        return 0.
    return score / min(len(actual), k)


def mapk(actual, predicted, k=3):
    """
    Source: https://github.com/benhamner/Metrics/blob/master/Python/ml_metrics/average_precision.py
    """
    return np.mean([apk(a, p, k) for a, p in zip(actual, predicted)])


def preds2catids(predictions):
    return pd.DataFrame(np.argsort(-predictions, axis=1)[:, :3], columns=['a', 'b', 'c'])


def top_3_accuracy(y_true, y_pred):
    return top_k_categorical_accuracy(y_true, y_pred, k=3)


STEPS = args.iter
EPOCHS = args.epoch
size = args.image_size
BASE_SIZE = args.raw_image_size
batchsize = 680

model = MobileNet(input_shape=(size, size, 1), alpha=1., weights=None, classes=NCATS)
model.compile(optimizer=Adam(lr=0.002), loss='categorical_crossentropy',
              metrics=[categorical_crossentropy, categorical_accuracy, top_3_accuracy])
model.summary()


def draw_cv2(raw_strokes, size=256, lw=6, time_color=True):
    img = np.zeros((BASE_SIZE, BASE_SIZE), np.uint8)
    for t, stroke in enumerate(raw_strokes):
        for i in range(len(stroke[0]) - 1):
            color = 255 - min(t, 10) * 13 if time_color else 255
            _ = cv2.line(img, (stroke[0][i], stroke[1][i]),
                         (stroke[0][i + 1], stroke[1][i + 1]), color, lw)
    if size != BASE_SIZE:
        return cv2.resize(img, (size, size))
    else:
        return img


def image_generator_xd(size, batchsize, ks, lw=6, time_color=True):
    while True:
        for k in np.random.permutation(ks):
            filename = os.path.join(DP_DIR, 'train_k{}.csv.gz'.format(k))
            for df in pd.read_csv(filename, chunksize=batchsize):
                df['drawing'] = df['drawing'].apply(ast.literal_eval)
                x = np.zeros((len(df), size, size, 1))
                for i, raw_strokes in enumerate(df.drawing.values):
                    x[i, :, :, 0] = draw_cv2(raw_strokes, size=size, lw=lw,
                                             time_color=time_color)
                x = preprocess_input(x).astype(np.float32)
                x = x if random.random() > 0.5 else np.fliplr(x)
                y = keras.utils.to_categorical(df.y, num_classes=NCATS)
                yield x, y


def df_to_image_array_xd(df, size, lw=6, time_color=True):
    df['drawing'] = df['drawing'].apply(ast.literal_eval)
    x = np.zeros((len(df), size, size, 1))
    for i, raw_strokes in enumerate(df.drawing.values):
        x[i, :, :, 0] = draw_cv2(raw_strokes, size=size, lw=lw, time_color=time_color)
    x = preprocess_input(x).astype(np.float32)
    return x


valid_df = pd.read_csv(os.path.join(DP_DIR, 'train_k{}.csv.gz'.format(NCSVS - 1)), nrows=34000)
x_valid = df_to_image_array_xd(valid_df, size)
y_valid = keras.utils.to_categorical(valid_df.y, num_classes=NCATS)
print(x_valid.shape, y_valid.shape)
print('Validation array memory {:.2f} GB'.format(x_valid.nbytes / 1024. ** 3))

train_datagen = image_generator_xd(size=size, batchsize=batchsize, ks=range(NCSVS - 1))

callbacks = [
    ReduceLROnPlateau(monitor='val_categorical_accuracy', factor=0.5, patience=5,
                      min_delta=0.005, mode='max', cooldown=3, verbose=1)
]
hists = []
hist = model.fit_generator(
    train_datagen, steps_per_epoch=STEPS, epochs=EPOCHS, verbose=1,
    validation_data=(x_valid, y_valid),
    callbacks=callbacks
)
hists.append(hist)

hist_df = pd.concat([pd.DataFrame(hist.history) for hist in hists], sort=True)
hist_df.index = np.arange(1, len(hist_df) + 1)
fig, axs = plt.subplots(nrows=2, sharex=True, figsize=(16, 10))
axs[0].plot(hist_df.val_categorical_accuracy, lw=5, label='Validation Accuracy')
axs[0].plot(hist_df.categorical_accuracy, lw=5, label='Training Accuracy')
axs[0].set_ylabel('Accuracy')
axs[0].set_xlabel('Epoch')
axs[0].grid()
axs[0].legend(loc=0)
axs[1].plot(hist_df.val_categorical_crossentropy, lw=5, label='Validation MLogLoss')
axs[1].plot(hist_df.categorical_crossentropy, lw=5, label='Training MLogLoss')
axs[1].set_ylabel('MLogLoss')
axs[1].set_xlabel('Epoch')
axs[1].grid()
axs[1].legend(loc=0)
fig.savefig('hist.png', dpi=300)
plt.show()

valid_predictions = model.predict(x_valid, batch_size=128, verbose=1)
map3 = mapk(valid_df[['y']].values, preds2catids(valid_predictions).values)
print('Map3: {:.3f}'.format(map3))

test = pd.read_csv(os.path.join(INPUT_DIR, 'test_simplified.csv'))
test.head()
x_test = df_to_image_array_xd(test, size)
print(test.shape, x_test.shape)
print('Test array memory {:.2f} GB'.format(x_test.nbytes / 1024. ** 3))

test_predictions = model.predict(x_test, batch_size=128, verbose=1)

top3 = preds2catids(test_predictions)
top3.head()
top3.shape

cats = list_all_categories()
id2cat = {k: cat.replace(' ', '_') for k, cat in enumerate(cats)}
top3cats = top3.replace(id2cat)

test['word'] = top3cats['a'] + ' ' + top3cats['b'] + ' ' + top3cats['c']
submission = test[['key_id', 'word']]
submission.to_csv('gs_mn_submission_{}.csv'.format(int(map3 * 10 ** 4)), index=False)

end = dt.datetime.now()
print('Latest run {}.\nTotal time {}s'.format(end, (end - start).seconds))

```




```
import argparse


class Options:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description='Parser for Doodle Classification Challenge')
        self.build_parser()

    def build_parser(self):
        parser = self.parser
        parser.add_argument('--iter', type=int, default=800,
                            help='Total number of steps (batches of samples) to yield from generator '
                                 'before declaring one epoch finished and starting the next epoch.')
        parser.add_argument('--epoch', type=int, default=16,
                            help='Number of epochs to train the model.')
        parser.add_argument('--raw-image-size', type=int, default=256,
                            help='Size of training images, default is 256 x 256.')
        parser.add_argument('--image-size', type=int, default=64,
                            help='Size of training images, default is 64 x 64.')
        parser.add_argument('--batch-size', type=int, default=680,
                            help='Number of samples per evaluation step.')
        parser.add_argument('--lr', type=float, default=0.002,
                            help='Learning rate, default is 0.002')
        parser.add_argument('--random-seed', type=int, default=1987,
                            help='Number of samples per evaluation step.')
        parser.add_argument('--input-dir', type=str, default='../input/quickdraw-doodle-recognition/',
                            help='Input file directory')
        parser.add_argument('--dp-dir', type=str, default='../input/shuffle-csvs/',
                            help='DP file directory')
        parser.add_argument('--num-csv', type=int, default=100)
        parser.add_argument('--num-class', type=int, default=340)

    def parse(self):
        return self.parser.parse_args()

    #
    #     subparsers = self.parser.add_subparsers(title='subcommands', dest='subcommand')
    #
    #     # training args
    #     train_arg = subparsers.add_parser('train',
    #                                       help='parser for training arguments')
    #     train_arg.add_argument('--ngf', type=int, default=32,
    #                            help='number of generator filter channels, default 128')
    #     train_arg.add_argument('--epochs', type=int, default=2,
    #                            help='number of training epochs, default is 2')
    #     train_arg.add_argument('--batch-size', type=int, default=4,
    #                            help='batch size for training, default is 4')
    #     train_arg.add_argument('--dataset', type=str, default='dataset/',
    #                            help='path to training dataset, the path should point to a folder '
    #                                 'containing another folder with all the training images')
    #     train_arg.add_argument('--style-folder', type=str, default='images/21styles/',
    #                            help='path to style-folder')
    #     train_arg.add_argument('--vgg-model-dir', type=str, default='models/',
    #                            help='directory for vgg, if model is not present in the directory it is downloaded')
    #     train_arg.add_argument('--save-model-dir', type=str, default='models/',
    #                            help='path to folder where trained model will be saved.')
    #     train_arg.add_argument('--image-size', type=int, default=256,
    #                            help='size of training images, default is 256 X 256')
    #     train_arg.add_argument('--style-size', type=int, default=256,
    #                            help='size of style-image, default is the original size of style image')
    #     train_arg.add_argument('--cuda', type=int, default=1,
    #                            help='set it to 1 for running on GPU, 0 for CPU')
    #     train_arg.add_argument('--seed', type=int, default=42,
    #                            help='random seed for training')
    #     train_arg.add_argument('--content-weight', type=float, default=2.0,
    #                            help='weight for content-loss, default is 1.0')
    #     train_arg.add_argument('--style-weight', type=float, default=4.0,
    #                            help='weight for style-loss, default is 5.0')
    #     train_arg.add_argument('--lr', type=float, default=1e-3,
    #                            help='learning rate, default is 0.001')
    #     train_arg.add_argument('--log-interval', type=int, default=500,
    #                            help='number of images after which the training loss is logged, default is 500')
    #     train_arg.add_argument('--resume', type=str, default=None,
    #                            help='resume if needed')
    #
    #     # optim args (Gatys CVPR 2016)
    #     optim_arg = subparsers.add_parser('optim',
    #                                       help='parser for optimization arguments')
    #     optim_arg.add_argument('--iters', type=int, default=500,
    #                            help='number of training iterations, default is 500')
    #     optim_arg.add_argument('--content-image', type=str, default='images/content/venice-boat.jpg',
    #                            help='path to content image you want to stylize')
    #     optim_arg.add_argument('--style-image', type=str, default='images/9styles/candy.jpg',
    #                            help='path to style-image')
    #     optim_arg.add_argument('--content-size', type=int, default=256,
    #                            help='factor for scaling down the content image')
    #     optim_arg.add_argument('--style-size', type=int, default=256,
    #                            help='size of style-image, default is the original size of style image')
    #     optim_arg.add_argument('--output-image', type=str, default='output.jpg',
    #                            help='path for saving the output image')
    #     optim_arg.add_argument('--vgg-model-dir', type=str, default='models/',
    #                            help='directory for vgg, if model is not present in the directory it is downloaded')
    #     optim_arg.add_argument('--cuda', type=int, default=1,
    #                            help='set it to 1 for running on GPU, 0 for CPU')
    #     optim_arg.add_argument('--content-weight', type=float, default=1.0,
    #                            help='weight for content-loss, default is 1.0')
    #     optim_arg.add_argument('--style-weight', type=float, default=5.0,
    #                            help='weight for style-loss, default is 5.0')
    #     optim_arg.add_argument('--lr', type=float, default=1e1,
    #                            help='learning rate, default is 0.001')
    #     optim_arg.add_argument('--log-interval', type=int, default=50,
    #                            help='number of images after which the training loss is logged, default is 50')
    #
    #     # evaluation args
    #     eval_arg = subparsers.add_parser('eval', help='parser for evaluation/stylizing arguments')
    #     eval_arg.add_argument('--ngf', type=int, default=32,
    #                           help='number of generator filter channels, default 128')
    #     eval_arg.add_argument('--content-image', type=str, required=True,
    #                           help='path to content image you want to stylize')
    #     eval_arg.add_argument('--style-image', type=str, default='images/9styles/candy.jpg',
    #                           help='path to style-image')
    #     eval_arg.add_argument('--content-size', type=int, default=256,
    #                           help='factor for scaling down the content image')
    #     eval_arg.add_argument('--style-size', type=int, default=256,
    #                           help='size of style-image, default is the original size of style image')
    #     eval_arg.add_argument('--style-folder', type=str, default='images/9styles/',
    #                           help='path to style-folder')
    #     eval_arg.add_argument('--output-image', type=str, default='output.jpg',
    #                           help='path for saving the output image')
    #     eval_arg.add_argument('--model', type=str, required=True,
    #                           help='saved model to be used for stylizing the image')
    #     eval_arg.add_argument('--cuda', type=int, default=1,
    #                           help='set it to 1 for running on GPU, 0 for CPU')
    #     eval_arg.add_argument('--vgg-model-dir', type=str, default='models/',
    #                           help='directory for vgg, if model is not present in the directory it is downloaded')
    #
    #
    # def parse(self):
    #     return self.parser.parse_args()

```