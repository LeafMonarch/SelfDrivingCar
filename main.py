import os
import ntpath
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.utils import shuffle
from dotenv import load_dotenv


num_bins = 25
samples_per_bin = 300

def main():
    load_dotenv()
    DIR_PATH = os.getenv('DIR_PATH')
    
    data1 = load_data(DIR_PATH, 'driving_log.csv')
    data2 = load_data(DIR_PATH, 'driving_log_2.csv') 
    
    bins1, centre1 = bin_and_plot_data(data1, title='Dataset 1 - before balancing')
    balanced1 = balance_data(data1, bins1)
    plot_balanced_data(balanced1, centre1, title='Dataset 1 - after balancing')

    bins2, centre2 = bin_and_plot_data(data2, title='Dataset 2 - before balancing')
    balanced2 = balance_data(data2, bins2)
    plot_balanced_data(balanced2, centre2, title='Dataset 2 - after balancing')

    combined = pd.concat([balanced1, balanced2], ignore_index=True)

    hist, bins_combined = np.histogram(combined['steering'], num_bins)
    centre_combined = (bins_combined[:-1] + bins_combined[1:]) * 0.5

    plt.figure()
    plt.bar(centre_combined, hist, width=0.05)
    plt.title('Combined balanced datasets')
    plt.show()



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