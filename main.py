import argparse
import json
import pathlib
import shutil
import subprocess
import sys

import tensorflow as tf

IMG_SIZE = 224
AUTOTUNE = tf.data.AUTOTUNE
SEED = 42


#------------------STARTING POINT------------------#
def load_tfds():
    import tensorflow_datasets as tfds
    (train, val) = tfds.load(
        "plant_village" ,
        split=["train[:85%]", "train[85%:]"],
        as_supervised=True,
        with_info=True,
        shuffle_files=True,
    )
    return train, val, info.features["label"].names

def load_folder(data_dir):
    data_dir = pathlib.Path(data_dir)
 opts = dict(image_size=(IMG_SIZE, IMG_SIZE), batch_size=None, label_mode="int", seed=SEED)
 if (data_dir / "train").is_dir() and (data_dir / "valid").is_dir():
 train = tf.keras.utils.image_dataset_from_directory(data_dir / "train", shuffle=True, **opts)
val = tf.keras.utils.image_dataset_from_directory(data_dir / "valid", shuffle=False, **opts)
