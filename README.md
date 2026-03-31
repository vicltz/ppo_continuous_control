## Udacity Deep RL NanoDegree - Continuous control project


![environnement](./images/reacher.gif "Environnement")

## Overview of the RL setting

### Description of the environnement
The environnement consist of 20 parallel 2-Dof robotic arms that can reach desired locations.
The desired location is displayed in the environnement as a green sphere. 

### Reward design
A reward signal of +0.1 is provided by the environnement for each timestep where the end effector of the robot arm is in the goal location (the sphere). The agent goal is to maintain its end effector in the sphere as long as possible.

### Observations (state space)
The state space (continuous) has 33 dimensions corresponding to position and rotation , velocity and angular velocities of the robot bodies in maximal coordinates,as well as the position of the target.

### Action space
The actions space is continuous and 4-dimensional and correspond to the forces applied on the robot joints.

### Solving the task
The task is episodic, and in order to solve the environment, we consider that the agent must get an average score of +30 over 100 consecutive episodes.
As opposed to most robotics application, the reward design, observations and action space are considered fixed and cannot be changed to improve the performance of the algorithm.

## Installation

This project was developped on Ubuntu 22.04.4 LTS.

Python dependencies are managed through conda (micromamba) and pip (when conda package not available).
Due to old dependencies related to Unity ML Agents, Python version is 3.6.15.

Here are some gross instructions to install and run the project (same as the previous navigation project):

First, install the banana env binaries:
Linux: [click here](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P2/Reacher/one_agent/Reacher_Linux.zip).

Then, install the python dependencies.

```
conda create -n udacity-navigation python=3.6
conda activate udacity-navigation
pip install gym
pip install box2d-py
pip install box2d
git clone https://github.com/udacity/Value-based-methods.git
cd Value-based-methods/python
pip install .
pip install torch==0.4.0
python -m ipykernel install --user --name udacity-navigation --display-name "udacity-navigation"
jupyter lab
```

Do not forget to switch the kernel to the freshly created udacity-navigation one.

The main entry is the `Continuous_Control.ipynb` file, you can train the agent in this notebook.

`ppo.py` contain implementation of the PPO algorithm. 
