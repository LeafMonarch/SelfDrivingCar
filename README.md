# SelfDrivingCar -- End-To-End Deep Learning
_Collaborative work with Jamie Duffy Creagh_

**Project Overview**  
This project implements an end-to-end deep learning self-driving car system using the Udacity Self-Driving Car Simulator.  
The goal was to:  
- Generate balanced training data using the simulator  
- Preprocess and explore the dataset  
- Train a Convolutional Neural Network (CNN)  
- Drive autonomously around both simulator tracks  
- Minimise overfitting  
- Optimise speed while maintaining stability  
- Use Git version control with structured commit messages  

**References**  
This project adheres to and references:
- [Udacity Self-Driving Car Simulator](https://github.com/udacity/self-driving-car-sim)
- [End-to-End Deep Learning for Self-Driving Cars](https://developer.nvidia.com/blog/deep-learning-self-driving-cars/)
- [https://chris.beams.io/git-commit](https://chris.beams.io/git-commit)

**Technologies Used**  
- Python 3.11  
- TensorFlow 2.18  
- OpenCV  
- NumPy  
- Pandas  
- Matplotlib  
- Scikit-learn  
- Flask  
- Socket.IO  
- Eventlet

All dependencies are listed in:  
requirements.txt  

**Simulator Tracks**  
Within Udacity's simulator, there are 2 existing tracks.
The first track serves as a training track, with mostly straight or gentle curving roads.  
The second track serves as a more complex track, with the addition of elevation and depression road, as well as sharp turns and shadows with higher contrast.  
And our final model will be successfully driving on both tracks in an autonomous mode.  

**Training Data Generation**  
**First and foremost**, prior to building the model, we self-recorded our training mode in the first track (simple training track).   
The **rule of self-driving recordings** is to govern ourselves so our speed remains under 10km/h, no hard-swerves, no reverse, and no brakes.  
These recording processes were lengthy due the self-imposed rules, however, it resulted in a quality data as we will prove it down this markdown file.  
Unfortunately due to storage size of the raw image data, I am unable to upload it to GitHub.  

Our recordings comprises of tens of laps, including:  
- 5+ Forward-Facing Centered Laps  
- 5+ Backward-Facing Centered Laps  
- 5+ Forward-Facing Soft-Swerve Laps  
- 5+ Backward-Facing Soft-Swerve Laps  

With quality data in hand, we then pre-process the data, ensuring a balance between data from the three cameras, **steering angle**, **throttle**, **reverse and speed**.  

**Data Preprocessing**  
We designed our preprocessing pipeline to match the **NVIDIA End-to-End architecture**.  
The first functionality we will coveris the **Camera Expansion**, where each simulator frame contains center, left, and right camera.  
Steering corrections were applied as well to teach the model a recovery behaviour.  

After that, we introduced **Steering Angle Balancing** as the original dataset was heavily biased toward zero steering.  
To combat this, we partitioned the steering angles into 25 bins, each bin being capped at:  
Steering Range |	Max Samples  
Near 0	| 15,000  
Moderate (<0.35) |	4,000  
Sharp (≥0.35)	| 2,500  
This helps us to prevent straight-driving bias while preserving the turn data.  

**Image Preprocessing **   
Each image undergoes:  
- Crop top and bottom (remove sky & car hood)  
- Convert RGB → YUV  
- Gaussian Blur (noise reduction)  
- Resize to (200 × 66)  
- Normalize pixel values to [0,1]  
- This matches NVIDIA’s architecture input requirements.

**Data Augmentation**  
Applied during training only:  
- Random brightness adjustment  
- Random shadow injection  
- Random horizontal panning (with steering correction)  
- Random horizontal flipping (with steering inversion)  
- Steering clipped to ±1.0  
- This improves generalisation and reduces overfitting.  

**Data Exploration**  
- Driving logs combined  
- Dataset split: 80% training / 20% validation  
- Steering distributions plotted before and after balancing  
 -Training and validation distributions verified to be similar  
Final dataset:  
- Balanced  
- Turn-aware  
- Augmentation-ready   
 -Suitable for CNN training  

**Model Architecture**   
The model is based on NVIDIA’s End-to-End CNN architecture.  

Architecture Summary  
```
Input (66, 200, 3)  

Conv2D (24 filters, 5x5, stride 2)  
Conv2D (36 filters, 5x5, stride 2)  
Conv2D (48 filters, 5x5, stride 2)  
Conv2D (64 filters, 3x3)  
Conv2D (64 filters, 3x3)  

Flatten  
Dense (100)  
Dropout (0.5)  
Dense (50)  
Dense (10)  
Dense (1 output)
```

Activation Function:  
- ELU  

Regularisation:  
- L2 Regularisation  
- Dropout (0.5)  
- Batch Normalisation

**Custom Loss Function**
A **Weighted Mean Squared Error (MSE)** was implemented:  
- Larger steering angles receive higher penalty    
- Small angles receive lower penalty    
This improves cornering performance.  

**Overfitting Prevention**  
- EarlyStopping  
- ReduceLROnPlateau  
- Dropout  
- Batch Normalisation  
- Data Augmentation  
 -Steering balancing  

**Model Testing & Performance**    
The trained model:  
- Drives autonomously around Track 1  
- Successfully generalises to Track 2  
- Handles:   
  - Sharp turns  
  - Elevation changes 
  - Shadow conditions  

Performance was improved iteratively by:   
- Adjusting learning rate  
- Adjusting batch size  
- Modifying bin caps  
- Tweaking PID gains  
- Testing multiple saved model versions

**PID Speed Controller**  
Steering is predicted by the neural network.  
Throttle is controlled using a **PID controller**:  

```
KP = 0.42  
KI = 0.0012  
KD = 0.05  
```

This ensures:  
- Smooth acceleration  
- Stable cornering speed   
- Reduced oscillation  
- Braking at high speed  
Target Speed: 22  
Speed Limit: 28

**How To Run**  
_Train Model_  
```
python main.py  
```

_Run Autonomous Driving_  
1. Start Udacity Simulator 
2. Select Autonomous Mode  
3. Run:   
```
python drive.py  
```

