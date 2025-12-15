import os
import ntpath
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
from sklearn.utils import shuffle
from dotenv import load_dotenv
import random  
import matplotlib.image as mpimg

num_bins = 25
samples_per_bin = 300

CROP_TOP = 24
CROP_BOTTOM = 7
CROP_LEFT = 0
CROP_RIGHT = 0

def main():
    load_dotenv()
    DATA_DIR_PATH = os.getenv('DATA_DIR_PATH')
    show_first_image_and_flip(DATA_DIR_PATH)


    # 1. Load Data
    data1 = load_data(DATA_DIR_PATH, 'driving_log.csv')
    data2 = load_data(DATA_DIR_PATH, 'driving_log_2.csv')

    # 2. Balance Data

    # Dataset 1
    bins1, centre1 = bin_and_plot_data(data1, title='Dataset 1 - before balancing')
    balanced1 = balance_data(data1, bins1)
    plot_balanced_data(balanced1, centre1, title='Dataset 1 - after balancing')

    # Dataset 2
    bins2, centre2 = bin_and_plot_data(data2, title='Dataset 2 - before balancing')
    balanced2 = balance_data(data2, bins2)
    plot_balanced_data(balanced2, centre2, title='Dataset 2 - after balancing')

    # 3. Combine Balanced Data
    combined = pd.concat([balanced1, balanced2], ignore_index=True)

    # 4. Flipping the Combined Balanced Data (dataframe only)
    flipped_combined = flip_data(combined)

    show_image_evolution(DATA_DIR_PATH)
    final_combined_data = pd.concat([combined, flipped_combined], ignore_index=True)
    print(f"There are {len(final_combined_data)} total data samples after we combined them all being flipped.")

    # 5. Plot the Final Augmented Data
    hist, bins_combined = np.histogram(final_combined_data['steering'], num_bins)
    centre_combined = (bins_combined[:-1] + bins_combined[1:]) * 0.5

    plt.figure()
    plt.bar(centre_combined, hist, width=0.05)
    plt.title('Final Augmented Dataset (Balanced and Flipped)')
    plt.show()

def show_image_evolution(datadir):
    img_dir = os.path.join(datadir, "IMG")
    images = [f for f in os.listdir(img_dir) if f.lower().endswith(".jpg")]
    img_path = os.path.join(img_dir, random.choice(images))

    original_bgr = cv2.imread(img_path)
    original = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)

    flipped = cv2.flip(original, 1)

    processed = img_preprocess(original.copy())
    cropped = crop_image(processed)

    fig, axs = plt.subplots(2, 2, figsize=(16, 9))
    fig.suptitle("Image Pre Processing", fontsize=16)
    fig.tight_layout()

    axs[0, 0].imshow(original)
    axs[0, 0].set_title("Original (RGB)")
    axs[0, 0].axis("off")

    axs[0, 1].imshow(flipped)
    axs[0, 1].set_title("Flipped (RGB)")
    axs[0, 1].axis("off")

    axs[1, 0].imshow(processed)
    axs[1, 0].set_title("Preprocessed (YUV + Blur + Resize + Norm)")
    axs[1, 0].axis("off")

    axs[1, 1].imshow(cropped)
    axs[1, 1].set_title("Preprocessed + Cropped")
    axs[1, 1].axis("off")

    plt.show()

def img_preprocess(img):
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img/255
    return img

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


def show_first_image_and_flip(datadir):
    img_dir = os.path.join(datadir, "IMG")

    # Get a list of image files in the folder  
    images = [f for f in os.listdir(img_dir) if f.lower().endswith((".jpg"))]
   
    # Take the first image in the folder
    img_path = os.path.join(img_dir, images[0])

    # Reads the image from the directory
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



def flip_data(data):
    flipped_data = data.copy()

    flipped_data['steering'] = flipped_data['steering'] * -1

    flipped_data['center'] = '_flip_' + flipped_data['center'].astype(str)
    flipped_data['left'] = '_flip_' + flipped_data['left'].astype(str)
    flipped_data['right'] = '_flip_' + flipped_data['right'].astype(str)

    print(f"There are {len(flipped_data)} are a total of data samples.")
    return flipped_data


def load_steering_img(datadir, data):
    image_path = []
    steerings = []
    for i in range(len(data)):
        indexed_data = data.iloc[i]
        center, left, right = indexed_data.iloc[0], indexed_data.iloc[1], indexed_data.iloc[2]
        image_path.append(os.path.join(datadir, center.strip()))
        steerings.append(float(indexed_data.iloc[3]))
    image_paths = np.asarray(image_path)
    steerings = np.array(steerings)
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



if __name__ == "__main__":
    main()
