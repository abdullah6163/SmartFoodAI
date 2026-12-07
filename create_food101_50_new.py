import os
import shutil
from sklearn.model_selection import train_test_split

# ===== PATHS =====
FOOD101_ROOT = r"D:\archive (2)\food-101"
OUTPUT_ROOT  = r"D:\SmartFood_new\dataset"

# ===== SPLITS =====
TRAIN_DIR = os.path.join(OUTPUT_ROOT, "train")
VAL_DIR   = os.path.join(OUTPUT_ROOT, "val")
TEST_DIR  = os.path.join(OUTPUT_ROOT, "test")

IMG_DIR  = os.path.join(FOOD101_ROOT, "images")
META_DIR = os.path.join(FOOD101_ROOT, "meta")

TRAIN_TXT = os.path.join(META_DIR, "train.txt")
TEST_TXT  = os.path.join(META_DIR, "test.txt")

EXT = ".jpg"

# ===== 50 CLASSES =====
CLASSES_50 = [
    "apple_pie", "baklava", "cheesecake", "chocolate_cake", "churros",
    "cup_cakes", "donuts", "ice_cream", "macarons", "tiramisu",

    "hamburger", "pizza", "lasagna", "ramen", "pho",
    "steak", "pork_chop", "grilled_salmon", "chicken_curry",
    "pad_thai", "paella", "spaghetti_bolognese", "ravioli",

    "caesar_salad", "caprese_salad", "greek_salad",
    "beet_salad", "seaweed_salad",

    "samosa", "spring_rolls", "fried_calamari",
    "fish_and_chips", "onion_rings", "french_fries",
    "chicken_wings",

    "clam_chowder", "lobster_bisque", "miso_soup",
    "hot_and_sour_soup", "oysters", "scallops",
    "shrimp_and_grits",

    "breakfast_burrito", "club_sandwich", "tacos",
    "pancakes", "french_toast", "omelette",
    "guacamole", "hummus"
]

assert len(CLASSES_50) == 50, "Class list must contain exactly 50 classes"


def read_txt(path):
    with open(path, "r") as f:
        return [line.strip() for line in f]


def copy_files(file_list, dst_root):
    for item in file_list:
        cls, img_id = item.split("/")
        src = os.path.join(IMG_DIR, cls, img_id + EXT)
        dst_dir = os.path.join(dst_root, cls)
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copy2(src, os.path.join(dst_dir, img_id + EXT))


def main():
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(VAL_DIR, exist_ok=True)
    os.makedirs(TEST_DIR, exist_ok=True)

    train_all = read_txt(TRAIN_TXT)
    test_all  = read_txt(TEST_TXT)

    train_sel = [x for x in train_all if x.split("/")[0] in CLASSES_50]
    test_sel  = [x for x in test_all if x.split("/")[0] in CLASSES_50]

    labels = [x.split("/")[0] for x in train_sel]

    train_sel, val_sel = train_test_split(
        train_sel,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    print("Train:", len(train_sel))
    print("Val  :", len(val_sel))
    print("Test :", len(test_sel))

    copy_files(train_sel, TRAIN_DIR)
    copy_files(val_sel, VAL_DIR)
    copy_files(test_sel, TEST_DIR)

    print("\n✅ Dataset ready at:", OUTPUT_ROOT)


if __name__ == "__main__":
    main()
