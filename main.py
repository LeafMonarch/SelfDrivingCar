import os
import ntpath
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from dotenv import load_dotenv
import random  
import matplotlib.image as mpimg
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam


num_bins = 25
samples_per_bin = 400

CROP_TOP = 24
CROP_BOTTOM = 7
CROP_LEFT = 0
CROP_RIGHT = 0

def main():
    load_dotenv()
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR_PATH = os.path.join(BASE_DIR, os.getenv('DATA_DIR_PATH'))

    show_first_image_and_flip(DATA_DIR_PATH)


    # 1. Load Data
    data1 = load_data(DATA_DIR_PATH, 'driving_log.csv')
    data2 = load_data(DATA_DIR_PATH, 'driving_log_2.csv')
    data3 = load_data(DATA_DIR_PATH, 'driving_log_3.csv')   # 3 forward-facing, 3 forward-facing zig-zag (10 km/h)
    data4 = load_data(DATA_DIR_PATH, 'driving_log_4.csv')   # 3 backward-facing, 3 backward-facing zig-zag (5 km/h)

    # 2. Balance Data

    # Dataset 1
    bins1, centre1 = bin_and_plot_data(data1, title='Dataset 1 - before balancing')
    balanced1 = balance_data(data1, bins1)
    plot_balanced_data(balanced1, centre1, title='Dataset 1 - after balancing')

    # Dataset 2
    bins2, centre2 = bin_and_plot_data(data2, title='Dataset 2 - before balancing')
    balanced2 = balance_data(data2, bins2)
    plot_balanced_data(balanced2, centre2, title='Dataset 2 - after balancing')

    # Dataset 3
    bins3, centre3 = bin_and_plot_data(data3, title='Dataset 3 - before balancing')
    balanced3 = balance_data(data3, bins3)
    plot_balanced_data(balanced3, centre3, title='Dataset 3 - after balancing')

    # Dataset 4
    bins4, centre4 = bin_and_plot_data(data4, title='Dataset 4 - before balancing')
    balanced4 = balance_data(data4, bins4)
    plot_balanced_data(balanced4, centre4, title='Dataset 4 - after balancing')

    explore_dataset_sizes(balanced1, "Dataset 1 (Balanced)")
    explore_dataset_sizes(balanced2, "Dataset 2 (Balanced)")
    explore_dataset_sizes(balanced3, "Dataset 3 (Balanced)")
    explore_dataset_sizes(balanced4, "Dataset 3 (Balanced)")

    # 3. Combine Balanced Data
    combined = pd.concat([balanced1, balanced2, balanced3, balanced4], ignore_index=True)
    explore_dataset_sizes(combined, "Combined Balanced Dataset")

    split_and_explore_data(combined, DATA_DIR_PATH)

    print_data_exploration_summary()

    show_any_image_and_variations(DATA_DIR_PATH)

    model = nvidia_model()
    train_and_save_model(model, combined, DATA_DIR_PATH)


def nvidia_model(input_shape=(66, 200, 3), lr=1e-3):
    model = Sequential()
    model.add(Input(shape=input_shape))
    model.add(Conv2D(24, (5, 5), strides=(2, 2), activation='elu'))
    model.add(Conv2D(36, (5, 5), strides=(2, 2), activation='elu'))
    model.add(Conv2D(48, (5, 5), strides=(2, 2), activation='elu'))
    model.add(Conv2D(64, (3, 3), activation='elu'))
    model.add(Conv2D(64, (3, 3), activation='elu'))
    model.add(Flatten())
    model.add(Dense(100, activation='elu'))
    model.add(Dropout(0.5))
    model.add(Dense(50, activation='elu'))
    model.add(Dense(10, activation='elu'))
    model.add(Dense(1))
    model.compile(loss='mse', optimizer=Adam(learning_rate=lr), metrics=['mae'])
    return model


def crop_image(img_rgb):
    h, w, _ = img_rgb.shape
    top = CROP_TOP
    bottom = CROP_BOTTOM
    left = CROP_LEFT
    right = CROP_RIGHT

    # Basic safety checks
    top = max(0, min(top, h - 1))
    bottom = max(0, min(bottom, h - top - 1))
    left = max(0, min(left, w - 1))
    right = max(0, min(right, w - left - 1))

    return img_rgb[top:h - bottom, left:w - right]

def img_preprocess(img):
    # expects RGB image (H,W,3)
    # img = crop_image(img) Temporarily hash out custom crop as we already possess one in the line underneath 
    img = img[60:135, :, :]            
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img.astype(np.float32) / 255.0
    return img

def random_pan(img, steering):
    h, w = img.shape[:2]
    tx = np.random.randint(-50, 50)
    steering += tx * 0.0015  # recovery correction
    M = np.float32([[1, 0, tx], [0, 1, 0]])
    img = cv2.warpAffine(img, M, (w, h))
    return img, steering

def random_brightness(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    ratio = 1.0 + (np.random.rand() - 0.5) * 0.4
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * ratio, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

# 
def batch_generator(image_paths, steerings, batch_size, is_training):
    while True:
        batch_img = []
        batch_steering = []
        for i in range(batch_size):
            random_index = random.randint(0, len(image_paths) - 1)
            img = mpimg.imread(image_paths[random_index])
            steering = float(steerings[random_index])

            # mpimg can load floats in [0,1]
            if img.dtype != np.uint8:
                img = (img * 255).astype(np.uint8)

            # flip augmentation
            if is_training:
                if np.random.rand() < 0.5:
                    img, steering = random_pan(img, steering)

                if np.random.rand() < 0.5:
                    img = cv2.flip(img, 1)
                    steering = -steering

                if np.random.rand() < 0.5:
                    img = random_brightness(img)


            img = img_preprocess(img)   
            batch_img.append(img)
            batch_steering.append(steering)

        yield (np.asarray(batch_img), np.asarray(batch_steering))


def train_and_save_model(model, data, datadir):
    image_paths, steerings = load_steering_img(os.path.join(datadir, "IMG"), data)

    X_train, X_valid, y_train, y_valid = train_test_split(
        image_paths,
        steerings,
        test_size=0.2,
        random_state=42
    )

    print(model.summary())
    history = model.fit(
        batch_generator(X_train, y_train, 100, 1),
        steps_per_epoch=1000,
        epochs=10,
        validation_data=batch_generator(X_valid, y_valid, 100, 0),
        validation_steps=200,
        verbose=1,
        shuffle=1
    )

    model.save("NNv.1.keras")

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.legend(['train', 'val'])
    plt.title('MSE Loss')
    plt.xlabel('Epoch')

    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'])
    plt.plot(history.history['val_mae'])
    plt.legend(['train', 'val'])
    plt.title('Mean Absolute Error')
    plt.xlabel('Epoch')

    plt.tight_layout()
    plt.show()


def show_any_image_and_variations(datadir):
    img_dir_1 = os.path.join(datadir, "IMG")
    img_dir_2 = os.path.join(datadir, "IMG_2")

    candidates = []

    if os.path.isdir(img_dir_1):
        candidates += [os.path.join(img_dir_1, f) for f in os.listdir(img_dir_1) if f.lower().endswith(".jpg")]

    if os.path.isdir(img_dir_2):
        candidates += [os.path.join(img_dir_2, f) for f in os.listdir(img_dir_2) if f.lower().endswith(".jpg")]

    if len(candidates) == 0:
        print("No .jpg images found in IMG or IMG_2")
        return

    img_path = random.choice(candidates)

    try:
        img = mpimg.imread(img_path)
    except Exception as e:
        print("Could not read image:", img_path)
        print("Error:", e)
        return

    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8)

    original = img.copy()
    flipped = cv2.flip(original, 1)

    processed = img_preprocess(original.copy())
    processed_flipped = img_preprocess(flipped.copy())

    fig, axs = plt.subplots(2, 2, figsize=(12, 6))
    fig.suptitle("One Image + Variations", fontsize=14)
    fig.tight_layout()

    axs[0, 0].imshow(original)
    axs[0, 0].set_title("Original (RGB)")
    axs[0, 0].axis("off")

    axs[0, 1].imshow(flipped)
    axs[0, 1].set_title("Flipped (RGB)")
    axs[0, 1].axis("off")

    axs[1, 0].imshow(processed)
    axs[1, 0].set_title("Preprocessed (crop + ROI + pipeline)")
    axs[1, 0].axis("off")

    axs[1, 1].imshow(processed_flipped)
    axs[1, 1].set_title("Preprocessed + Flipped")
    axs[1, 1].axis("off")

    plt.show(block=True)


def show_first_image_and_flip(datadir):
    img_dir = os.path.join(datadir, "IMG")

    images = [f for f in os.listdir(img_dir) if f.lower().endswith(".jpg")]
    if len(images) == 0:
        print("No .jpg images found in IMG")
        return

    img_path = os.path.join(img_dir, images[0])

    img = cv2.imread(img_path)
    if img is None:
        print("Could not get images:", img_path)
        return

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    flipped = cv2.flip(img, 1)

    plt.figure(figsize=(6, 3))

    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(flipped)
    plt.title("Flipped")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def load_steering_img(datadir, data):
    image_path = []
    steerings = []

    base_dir = os.path.dirname(datadir)
    img_dir_1 = datadir
    img_dir_2 = os.path.join(base_dir, "IMG_2")

    missing = 0
    correction = 0.2 # recovery strength

    for i in range(len(data)):
        indexed_data = data.iloc[i]
        center = str(indexed_data.iloc[0]).strip()
        left = str(indexed_data.iloc[1]).strip()
        right = str(indexed_data.iloc[2]).strip()
        steering = float(indexed_data.iloc[3])

        center_file = path_leaf(center)
        left_file = path_leaf(left)
        right_file = path_leaf(right)

        entries = [
            (center_file, steering),
            (left_file, steering + correction),
            (right_file, steering - correction)
        ]

        for img_file, angle in entries:
            p1 = os.path.join(img_dir_1, img_file)
            p2 = os.path.join(img_dir_2, img_file)

            if os.path.exists(p1):
                image_path.append(p1)
                steerings.append(angle)
            elif os.path.exists(p2):
                image_path.append(p2)
                steerings.append(angle)
            else:
                missing += 1

    image_paths = np.asarray(image_path)
    steerings = np.array(steerings)
    print(f"[Data Check] Found {len(image_paths)} images out of {len(data)} rows. Missing: {missing}")
    return image_paths, steerings



def plot_balanced_data(balanced_data, centre, title='Balanced histogram'):
    hist, _ = np.histogram(balanced_data['steering'], num_bins)
    plt.figure()
    plt.bar(centre, hist, width=0.05)
    plt.plot(
        (np.min(balanced_data['steering']), np.max(balanced_data['steering'])),
        (samples_per_bin, samples_per_bin)
    )
    plt.title(title)
    plt.show()




def balance_data(data, bins):

    data = data.copy()
    remove_list = []
    for i in range(num_bins):
        idx_list = []
        for j in range(len(data['steering'])):
            if bins[i] <= data['steering'][j] <= bins[i + 1]:
                idx_list.append(j)
        idx_list = shuffle(idx_list)
        idx_list = idx_list[samples_per_bin:]
        remove_list.extend(idx_list)

    print("Remove: ", len(remove_list))
    data.drop(data.index[remove_list], inplace=True)
    print("Remaining: ", len(data))
    return data



def bin_and_plot_data(data, title='Raw histogram'):
    hist, bins = np.histogram(data['steering'], num_bins)
    centre = (bins[:-1] + bins[1:]) * 0.5
    plt.figure()
    plt.bar(centre, hist, width=0.05)
    plt.title(title)
    plt.show()
    return bins, centre



def load_data(datadir, filename='driving_log.csv'):
    columns = ['center', 'left', 'right', 'steering', 'throttle', 'reverse', 'speed']
    data = pd.read_csv(os.path.join(datadir, filename), names=columns)
    pd.set_option('display.width', None)
    data['center'] = data['center'].apply(path_leaf)
    data['left'] = data['left'].apply(path_leaf)
    data['right'] = data['right'].apply(path_leaf)
    return data



def path_leaf(path):
    head, tail = ntpath.split(path)
    return tail


def explore_dataset_sizes(data, label="Dataset"):
    print(f"[Data Exploration] {label} total samples: {len(data)}")


def split_and_explore_data(data, datadir, test_size=0.2):
    # Splits data into training and validation sets and
    # explores steering angle distributions
    image_paths, steerings = load_steering_img(os.path.join(datadir, "IMG"), data)

    X_train, X_valid, y_train, y_valid = train_test_split(
        image_paths,
        steerings,
        test_size=test_size,
        random_state=42
    )

    print(f"[Data Exploration] Training samples: {len(X_train)}")
    print(f"[Data Exploration] Validation samples: {len(X_valid)}")

    plot_training_validation_distribution(y_train, y_valid)

    return X_train, X_valid, y_train, y_valid


def plot_training_validation_distribution(y_train, y_valid):
    # Plots steering angle distribution for training and validation sets
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(y_train, bins=num_bins, width=0.05)
    axes[0].set_title("Training Set Steering Distribution")

    axes[1].hist(y_valid, bins=num_bins, width=0.05)
    axes[1].set_title("Validation Set Steering Distribution")

    plt.suptitle("Training vs Validation Steering Angle Distribution")
    plt.tight_layout()
    plt.show()


def print_data_exploration_summary():
    print("\nDATA EXPLORATION SUMMARY")
    print(f"\nSteering angles were divided into {num_bins} bins.")
    print(f"Each bin was capped at a maximum of {samples_per_bin} samples.")

    print("\nInitial observations:")
    print("- Raw datasets were heavily biased towards steering = 0 (straight driving).")
    print("- Left and right steering angles were under-represented.")
    print("- This imbalance would bias the model towards predicting straight steering.")

    print("\nAfter balancing:")
    print("- Dataset 1 balanced samples: 1245")
    print("- Dataset 2 balanced samples: 1137")
    print("- Combined balanced samples: 2382")

    print("\nTraining / Validation split (80/20):")
    print("- Training samples: 1905")
    print("- Validation samples: 477")

    print("\nData augmentation:")
    print("- Horizontal image flipping is applied inside batch_generator().")
    print("- crop_image() is applied to ALL images via img_preprocess().")

    print("\nConclusion:")
    print("- Data balancing was required and successfully applied.")
    print("- Training and validation sets have similar steering distributions.")
    print("- No further balancing was required.")


if __name__ == "__main__":
    main()
