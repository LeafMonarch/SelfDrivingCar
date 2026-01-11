import os
import ntpath
import random
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from dotenv import load_dotenv

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, Flatten, Dense, Dropout,
    Input, BatchNormalization
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau



num_bins = 25

# Steering clip value for data augmentation: this limits extreme steering angles to prevent major swerving during automation
STEERING_CLIP = 1.0


BATCH_SIZE = 200
EPOCHS = 45

np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)



def main():
    load_dotenv()

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR_PATH = os.path.join(BASE_DIR, os.getenv("DATA_DIR_PATH"))

    show_first_image_and_flip(DATA_DIR_PATH)
    
    data1 = load_data(DATA_DIR_PATH, "driving_log.csv")
    data2 = load_data(DATA_DIR_PATH, "driving_log_2.csv")
    data3 = load_data(DATA_DIR_PATH, "driving_log_3.csv")
    data4 = load_data(DATA_DIR_PATH, "driving_log_4.csv")
    data5 = load_data(DATA_DIR_PATH, "driving_log_5.csv")
    data6 = load_data(DATA_DIR_PATH, "driving_log_6.csv")

    # Combine all data into one DataFrame
    combined_raw = pd.concat(
        [data1, data2, data3, data4, data5, data6],
        ignore_index=True
    )

    
    data_dirs = [
        os.path.join(DATA_DIR_PATH, d)
        for d in ["IMG", "IMG_2", "IMG_3", "IMG_4", "IMG_5", "IMG_6"]
    ]



    explore = explore_cameras(combined_raw, data_dirs)

    # Bin the steering angles and plot the distribution before balancing
    bins, centres = bin_and_plot_data(
        explore, "Explor Camera Dataset (Pre-Balance)"
    )

    # Balance the dataset to reduce bias towards straight driving
    balanced = balance_data(explore, bins)
    
    print_data_exploration_summary(len(balanced))

    # Plot the balanced dataset distribution
    plot_balanced_data(
        balanced, "Explor Camera Dataset (Balanced)"
    )

    # Print the size of the final dataset
    explore_dataset_sizes(balanced, "Final Training Dataset")

    # Extract image paths and steering angles from the balanced dataset
    image_paths = balanced["image"].values
    steerings = balanced["steering"].values

    # Split the data into training and validation sets (80% train, 20% validation)
    X_train, X_valid, y_train, y_valid = train_test_split(
        image_paths,
        steerings,
        test_size=0.2,
        random_state=42
    )

    # Plot the distribution of steering angles in training and validation sets
    plot_training_validation_distribution(y_train, y_valid)

    # Print a summary of the data exploration
    
    

    # Create the neural network model
    model = nvidia_model()

    # Train the model and save it
    #train_and_save_model(model, X_train, y_train, X_valid, y_valid)




### CHAT GPT ###

# Custom loss function that gives higher weight to larger steering angles to improve handling of turns
def weighted_mse(y_true, y_pred):
    weight = 1.0 + 4.0 * tf.abs(y_true)
    return tf.reduce_mean(weight * tf.square(y_true - y_pred))


# Neural network model based on NVIDIA's architecture for autonomous driving
def nvidia_model(input_shape=(66, 200, 3), lr=1e-3):
    model = Sequential([
        Input(shape=input_shape),  # Input layer for images of shape (66, 200, 3)

        # Convolutional layers to extract features from images
        Conv2D(24, (5, 5), strides=(2, 2), activation='elu'),  # First conv layer with 24 filters
        BatchNormalization(),  # Normalize to stabilize training

        Conv2D(36, (5, 5), strides=(2, 2), activation='elu'),  # Second conv layer with 36 filters
        BatchNormalization(),

        Conv2D(48, (5, 5), strides=(2, 2),
               activation='elu', kernel_regularizer=l2(1e-4)),  # Third conv layer with regularization
        BatchNormalization(),

        Conv2D(64, (3, 3), activation='elu'),  # Fourth conv layer with 64 filters
        Conv2D(64, (3, 3), activation='elu'),  # Fifth conv layer

        Flatten(),  # Flatten the output for dense layers
        Dense(100, activation='elu'),  # Fully connected layer
        Dropout(0.5),  # Dropout to prevent overfitting
        Dense(50, activation='elu'),  # Another fully connected layer
        Dense(10, activation='elu'),  # Smaller fully connected layer
        Dense(1)  # Output layer for steering angle prediction
    ])

    # Compile the model with Adam optimizer, custom loss, and MAE metric
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss=weighted_mse,
        metrics=['mae']
    )

    return model


# Image cropping parameters: remove top and bottom parts to focus on the road
CROP_TOP = 24
CROP_BOTTOM = 7
CROP_LEFT = 0
CROP_RIGHT = 0

# Function to crop the image by removing specified borders
def crop_image(img_rgb):
    h, w, _ = img_rgb.shape
    top = max(0, min(CROP_TOP, h - 1))
    bottom = max(0, min(CROP_BOTTOM, h - top - 1))
    left = max(0, min(CROP_LEFT, w - 1))
    right = max(0, min(CROP_RIGHT, w - left - 1))
    return img_rgb[top:h - bottom, left:w - right]


# Function to preprocess images: crop, convert color space, blur, resize, and normalize
def img_preprocess(img):
    img = crop_image(img)  # Crop the image
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)  # Convert to YUV color space
    img = cv2.GaussianBlur(img, (3, 3), 0)  # Apply Gaussian blur to reduce noise
    img = cv2.resize(img, (200, 66))  # Resize to match model input
    return img.astype(np.float32) / 255.0  # Normalize pixel values to [0, 1]




# Function to randomly pan the image horizontally and adjust steering accordingly

### CHAT GPT ###
def random_pan(img, steering):
    h, w = img.shape[:2]
    tx = np.random.randint(-50, 50)  # Random horizontal shift
    steering += tx * 0.002  # Adjust steering based on shift
    M = np.float32([[1, 0, tx], [0, 1, 0]])  # Translation matrix
    img = cv2.warpAffine(img, M, (w, h))  # Apply the shift
    return img, steering



# Function to randomly adjust the brightness of the image
def random_brightness(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)  # Convert to YUV color space
    hsv[:, :, 2] = np.clip( hsv[:, :, 2] * np.random.uniform(0.7, 1.3), 0, 255)  # Scale brightness randomly
    return cv2.cvtColor(hsv, cv2.COLOR_RGB2YUV)  



### Chat GPT ###

# Function to add random shadows to the image
def random_shadow(img):
    img = img.copy()  # Make a copy to avoid modifying the original
    h, w = img.shape[:2]
    x1, x2 = np.random.randint(0, w, 2)  # Random positions for shadow
    mask = np.zeros((h, w))  # Create a mask
    mask[:, min(x1, x2):max(x1, x2)] = 1  # Set shadow area
    alpha = np.random.uniform(0.6, 0.85)  # Random darkness level
    img[mask == 1] = (img[mask == 1] * alpha).astype(np.uint8)  # Apply shadow
    return img


# Function to explore the dataset by using images from left, center, and right cameras with steering corrections
def explore_cameras(data, data_dirs, correction=0.25):
    rows = []

    for i, row in data.iterrows():
        base_steering = float(row['steering'])

        # List of image_file and adjusted_steering for each camera
        cams = [
            (row['center'], base_steering), 
            (row['left'], base_steering + correction),  
            (row['right'], base_steering - correction)  
        ]

        for img_file, steering in cams:
            for d in data_dirs:
                path = os.path.join(d, img_file.strip())
                if os.path.exists(path):
                    rows.append({
                        "image": path,
                        "steering": steering
                    })
                    break  # Use the first directory that has the image

    return pd.DataFrame(rows)


# Function to generate batches of images and steerings for training/validation
def batch_generator(image_paths, steerings, batch_size, is_training):
    while True:  
        batch_img, batch_steering = [], []

        for _ in range(batch_size):
            idx = random.randint(0, len(image_paths) - 1) 
            img = mpimg.imread(image_paths[idx])  
            steering = float(steerings[idx])

            if img.dtype != np.uint8:
                img = (img * 255).astype(np.uint8)  # Convert to uint8 

            if is_training:  
                if np.random.rand() < 0.5:
                    img = random_brightness(img)  # Random brightness
                if np.random.rand() < 0.5:
                    img = random_shadow(img)  # Random shadow
                if np.random.rand() < 0.5:
                    img, steering = random_pan(img, steering)  # Random pan
                if np.random.rand() < 0.5:
                    img = cv2.flip(img, 1)  # Horizontal flip
                    steering = -steering  # Negate steering for flip

            steering = np.clip(steering, -STEERING_CLIP, STEERING_CLIP)  # Clip steering
            img = img_preprocess(img)  # Preprocess image

            batch_img.append(img)
            batch_steering.append(steering)

        yield np.asarray(batch_img), np.asarray(batch_steering)  



# DATA LOADING AND PROCESSING


def load_steering_img_combined(data, data_dirs, correction=0.25):
    image_paths, steerings = [], []

    for _, row in data.iterrows():
        steering = float(row['steering'])
        cams = [
            (row['center'], steering),
            (row['left'], steering + correction),
            (row['right'], steering - correction)
        ]

        for img_file, angle in cams:
            for d in data_dirs:
                path = os.path.join(d, img_file.strip())
                if os.path.exists(path):
                    image_paths.append(path)
                    steerings.append(angle)
                    break

    return np.array(image_paths), np.array(steerings)


# Function to train the model and save it to a file
def train_and_save_model(model, X_train, y_train, X_valid, y_valid):
    # Callbacks to stop early if no improvement and reduce learning rate
    callbacks = [
        EarlyStopping(patience=4, restore_best_weights=True),  # Stop if val loss doesn't improve
        ReduceLROnPlateau(patience=2, factor=0.5, min_lr=1e-5)  
    ]

    # Train the model using generators for batches
    history = model.fit(
        batch_generator(X_train, y_train, BATCH_SIZE, True),  
        steps_per_epoch=len(X_train) // BATCH_SIZE,  # Steps per epoch
        epochs=EPOCHS,  # Total epochs
        validation_data=batch_generator(X_valid, y_valid, BATCH_SIZE, False),  
        validation_steps=len(X_valid) // BATCH_SIZE, 
        callbacks=callbacks,  
        verbose=1  
    )

    model.save("NNv7_weighted.keras")  
    plot_training_curves(history)  # Plot loss and MAE curves



# UTILITY AND PLOTTING FUNCTIONS


# Function to plot training and validation loss and MAE curves
def plot_training_curves(history):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'])  # Training loss
    plt.plot(history.history['val_loss'])  # Validation loss
    plt.title("Weighted MSE")
    plt.legend(["Train", "Val"])

    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'])  # Training MAE
    plt.plot(history.history['val_mae'])  # Validation MAE
    plt.title("MAE")
    plt.legend(["Train", "Val"])
    plt.show()


# Function to bin steering data and plot the histogram
def bin_and_plot_data(data, title):
    hist, bins = np.histogram(data['steering'], num_bins)  # Create histogram
    centres = (bins[:-1] + bins[1:]) * 0.5  
    plt.figure()
    plt.bar(centres, hist, width=0.05) 
    plt.title(title)
    plt.show()
    return bins, centres


# Function to balance the dataset by limiting samples per steering bin


### Chat GPT ###
def balance_data(data, bins):
    data = data.copy()
    remove = []

    for i in range(num_bins):
        idx = data.index[
            (data['steering'] >= bins[i]) &
            (data['steering'] < bins[i + 1])
        ].tolist()
        idx = shuffle(idx)  # Shuffle indices

        center = (bins[i] + bins[i + 1]) / 2
        # Set capacity based on steering angle: more for straight, less for turns
        cap = 15000 if abs(center) < 0.05 else 4000 if abs(center) < 0.35 else 2500
        remove.extend(idx[cap:])  # Mark excess samples for removal

    data.drop(index=remove, inplace=True)  # Remove excess samples
    return data




# Function to plot the balanced data histogram
def plot_balanced_data(data, title):
    hist, bins = np.histogram(data['steering'], num_bins)
    centres = (bins[:-1] + bins[1:]) * 0.5
    plt.figure()
    plt.bar(centres, hist, width=0.05)
    plt.title(title)
    plt.show()


def load_data(datadir, filename):
    columns = ['center', 'left', 'right', 'steering', 'throttle', 'reverse', 'speed']
    data = pd.read_csv(os.path.join(datadir, filename), names=columns)
    for c in ['center', 'left', 'right']:
        data[c] = data[c].apply(lambda x: ntpath.split(x)[1])
    return data


def explore_dataset_sizes(data, label):
    print(f"[Data] {label}: {len(data)} samples")


# Function to plot histograms of training and validation steering distributions
def plot_training_validation_distribution(y_train, y_valid):
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.hist(y_train, bins=num_bins)
    plt.title("Training Steering")

    plt.subplot(1, 2, 2)
    plt.hist(y_valid, bins=num_bins)
    plt.title("Validation Steering")
    plt.show()

# Function to show the first image in the dataset and its horizontal flip
def show_first_image_and_flip(datadir):
    img_dir = os.path.join(datadir, "IMG")
    img_path = os.path.join(img_dir, os.listdir(img_dir)[0])
    img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_RGB2YUV)
    plt.figure(figsize=(6, 3))
    plt.subplot(1, 2, 1); plt.imshow(img); plt.axis("off")
    plt.subplot(1, 2, 2); plt.imshow(cv2.flip(img, 1)); plt.axis("off")
    plt.show()



def print_data_exploration_summary(total_samples):
    print("\n DATA EXPLORATION SUMMARY ")

    print("- Six driving logs were loaded and combined.")
    print(f"- Steering angles were divided into {num_bins} bins.(Anymore would cause confusion to our model) ")
    print("- The unbalanced dataset showed a strong bias toward near-zero steering.")

    print("- Bins close to zero steering were capped at 15,000 samples.(Arbitrary number) ")
    print("- Bins with moderate steering (< 0.35 steering angle) were capped at 4,000 samples.")
    print("  This keeps enough turning data without letting gentle turns dominate.")
    print("- Bins with sharp steering (>= 0.35 steering angle) were capped at 2,500 samples.")

    print("\nFinal dataset:")
    print("- After balancing, steering distribution is approximately symmetric.")
    print("- Left and right turns are well represented.")
    print(f"- Total samples after combining and balancing: {total_samples}")

    print("\nTraining / validation split:")
    print("- Data was split 80% training / 20% validation.")
    print("- Both sets share similar steering distributions.")

    print("\nOnline data augmentation (training only):")
    print("- Random brightness adjustment")
    print("- Random shadow injection")
    print("- Random horizontal panning with steering correction")
    print("- Random horizontal flipping with steering inversion")
    print(f"- Steering values are clipped to ±{STEERING_CLIP}")

    print("\nModel alignment:")
    print("- Images are cropped, converted to YUV, blurred, resized to (66, 200).")
    print("- Preprocessing matches NVIDIA end-to-end driving architecture.")
    print("- A weighted MSE loss emphasizes larger steering angles.")

    print("\nConclusion:")
    print("- The dataset is balanced, turn-aware, and augmentation-rich.")
    print("- The data pipeline is explicitly designed to support stable cornering.")
    print("- No further balancing or resampling is required.")

  



if __name__ == "__main__":
    main()
