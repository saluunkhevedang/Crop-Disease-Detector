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