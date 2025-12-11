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
    data = load_data(DIR_PATH)
    bins, centre = bin_and_plot_data(data)
    balanced_data = balance_data(data, bins)
    plot_balanced_data(balanced_data, centre)

    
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
        
    
def plot_balanced_data(balanced_data, centre):
    hist, _ = np.histogram(balanced_data['steering'], num_bins)
    plt.bar(centre, hist, width=0.05)
    plt.plot((np.min(balanced_data['steering']), np.max(balanced_data['steering'])), (samples_per_bin, samples_per_bin))
    plt.show()
    
    
def balance_data(data, bins):
    remove_list = []
    for i in range(num_bins):
        list_ = []
        for j in range(len(data['steering'])):
            if bins[i] <= data['steering'][j] <= bins[i+1]:
                list_.append(j)
        list_ = shuffle(list_)
        list_ = list_[samples_per_bin:]
        remove_list.extend(list_)
    print("Remove: ", len(remove_list))
    data.drop(data.index[remove_list], inplace=True)
    print("Remaining: ", len(data))
    return data
    
    
def bin_and_plot_data(data):
    hist, bins = np.histogram(data['steering'], num_bins)
    #print(bins)
    centre = (bins[:-1] + bins[1:])*0.5
    plt.bar(centre, hist, width=0.05)
    plt.show()
    return bins, centre
    
def load_data(datadir):
    columns = ['center', 'left', 'right', 'steering', 'throttle', 'reverse', 'speed']
    data = pd.read_csv(os.path.join(datadir, 'driving_log.csv'), names = columns)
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