PROJECT OVERVIEW

This project uses a deep learning model to predict a person's age and race from an image. It is built using the Keras Functional API, which allows for a single model to have multiple outputs. The model is trained on the UTKFace dataset.

REQUIREMENTS

To run this code you will need the following Python libraries installed
tensorflow
keras
pandas
numpy
matplotlib
scikit-learn

CODE EXPLANATION

The code is organized into five main sections.

DATA PREPARATION

The first step is to prepare the image data for the model. The code iterates through all the image files in the utkface_aligned_cropped directory. It parses the filename of each image to extract the age and race. For example, a file named 25_1_0_20170104000000.jpg provides an age of 25 and a race of 0. This information is stored in a pandas DataFrame along with the image file path. The DataFrame is then split into training and validation sets to properly evaluate the model.

DATA GENERATORS

Image data generators are used to efficiently load and preprocess images. The ImageDataGenerator rescales the images to a value between 0 and 1. For the training data, it also applies data augmentation techniques like rotation and zooming to help the model learn more robust features. Since our model has two outputs, a custom Python generator function is created. This function wraps the standard data generator and formats the labels into a dictionary. This dictionary has keys named age_output and race_output to match the names of the model's final layers.

MODEL ARCHITECTURE

The model is built using the Functional API in Keras. It uses a pre-trained ResNet50 convolutional neural network as its base. The top classification layers of ResNet50 are removed, and the base model is frozen so its weights do not change during training. The output of the base model is passed into two separate branches.

The Age Branch is designed for regression. It consists of a few dense layers followed by a single output neuron with no activation function, which is suitable for predicting a continuous value like age.

The Race Branch is designed for classification. It also has a few dense layers, but its final layer has five neurons, one for each of the five race categories. It uses a softmax activation function to output a probability distribution over the race classes.

The final model is created by connecting the base model's input to the two output branches.

COMPILATION AND TRAINING

The model is compiled with a different loss function for each output. For age prediction, it uses Mean Squared Error (mse), which measures the difference between the predicted and actual ages. For race prediction, it uses sparse_categorical_crossentropy, which is a common loss function for multi-class classification. The training process uses the custom data generators to feed batches of images and their corresponding dictionary of labels to the model.

MAKING PREDICTIONS

After the model is trained, it can be used to predict the age and race of new images. To do this, a new image is loaded and resized to 224 by 224 pixels. The image is then converted to a numpy array and rescaled. The model.predict() method is called with this preprocessed image. The model returns two arrays. The first array contains the predicted age, and the second contains the probabilities for each race. The race with the highest probability is selected as the final prediction.

HOW TO RUN THE CODE

Download the UTKFace dataset and unzip it into the utkface_aligned_cropped folder.

Ensure all required libraries are installed.

Run the Python script. It will train the model and then print the predicted age and race for a new test image.
