# Run the MARULA forecasting model.
# pylint: disable=wrong-import-position
import os
import sys
from argparse import ArgumentParser

# sys.path.append(os.path.abspath(__file__ + '/../..'))
# os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch

import marula_framework

torch.set_num_threads(4) # aviod high cpu avg usage

def parse_args():
    parser = ArgumentParser(description='Run the MARULA forecasting model.')
    parser.add_argument('-c', '--cfg', default='configs/marula/Alameda.py', help='training config')
    parser.add_argument('-g', '--gpus', default='0', help='visible gpus')
    return parser.parse_args()

def main():
    args = parse_args()
    marula_framework.launch_training(args.cfg, args.gpus, node_rank=0)


if __name__ == '__main__':
    main()


