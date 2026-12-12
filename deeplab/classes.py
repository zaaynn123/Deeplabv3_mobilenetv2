"""Class definitions for the 11-class Cityscapes dataset.

The dataset (Arham-Imran/cityscape_11_classes on the Hugging Face Hub) stores
classes as pixel values 1-11 and unlabelled pixels as 0. Training uses class
indices 0-10, so labels are shifted down by one and unlabelled pixels become
IGNORE_INDEX, which the loss and the metrics skip.
"""

CLASSES = (
    "road",
    "sidewalk",
    "building",
    "signboard",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "car",
    "htv",  # heavy transport vehicle: truck, bus, train
    "cycle",  # bicycle and motorcycle
)
NUM_CLASSES = len(CLASSES)
IGNORE_INDEX = 255
LABEL_OFFSET = 1

# Colours for visualisation, close to the Cityscapes palette.
PALETTE = (
    (128, 64, 128),  # road
    (244, 35, 232),  # sidewalk
    (70, 70, 70),  # building
    (220, 220, 0),  # signboard
    (107, 142, 35),  # vegetation
    (152, 251, 152),  # terrain
    (70, 130, 180),  # sky
    (220, 20, 60),  # person
    (0, 0, 142),  # car
    (0, 60, 100),  # htv
    (119, 11, 32),  # cycle
)
