# style-transfer-project

Neural style transfer and fast neural style transfer in PyTorch, written for my
bachelor thesis ([thesis source](https://github.com/christophstach/style-transfer-bachelor-thesis)).

Prerequisites:

 - python3.6

Recommendations:
 - run `virtualenv -p /usr/bin/python3.6 .venv` to setup virtualenv
 - run `source .venv/bin/activate` to activate virtualenv

Installation:

 - run `pip install -r requirements.txt` to install packages require for this project
 
Run:

 - notebooks are located in the subfolder ./notebooks
 - scripts to train networks and to make experiments are located in the subfolder ./scripts
 - to experiment with neural style transfer run ./notebooks/run-slow.ipynb
 - to experiment with fast neural style transfer run ./notebooks/run-fast.ipynb
 - to see a summary for supported network archtiectures run ./notebooks/run-summary.ipynb
 - run all scripts from root folder of the project
