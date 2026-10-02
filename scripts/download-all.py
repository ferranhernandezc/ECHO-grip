import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import get_dataset, KHopTransform
import argparse


parser = argparse.ArgumentParser(description="Download datasets with K-Hop Transformation")
parser.add_argument('--root', type=str, default='./data', help='Root directory for dataset storage')
parser.add_argument('--khop', type=int, default=None, help='K value for K-Hop Transformation')
parser.add_argument('--k', type=int, default=1, help='K value for TRIP Transformation')
parser.add_argument('--task', type=str, default=None, help='Task name (e.g., diam, ecc, sssp, charge, energy, ecc-trip)')
args = parser.parse_args()

if args.task == 'ecc-trip':
    k_values = [1, 2, 3, 4]
    transform = None if args.khop is None else KHopTransform(k=args.khop)
    for k in k_values:
        print(f"Downloading dataset for task: ecc (for ecc-trip range) with k={k}")
        data_train, data_val, data_test, num_feat, num_class = get_dataset(
            root=args.root,
            task='ecc', 
            pre_transform=transform,
            k=k
        )
elif args.task == 'charge-trip':
    k_values = [1, 2, 3, 4]
    transform = None if args.khop is None else KHopTransform(k=args.khop)
    for k in k_values:
        print(f"Downloading dataset for task: charge (for charge-trip range) with k={k}")
        data_train, data_val, data_test, num_feat, num_class = get_dataset(
            root=args.root,
            task='charge',
            pre_transform=transform,
            k=k
        )
else:
    tasks = ['diam', 'ecc', 'sssp', 'charge', 'energy'] if args.task is None else [args.task]

    transform = None if args.khop is None else KHopTransform(k=args.khop)

    for t in tasks:
        print(f"Downloading dataset for task: {t} with khop={args.khop} and k={args.k}")
        data_train, data_val, data_test, num_feat, num_class = get_dataset(
            root=args.root,
            task=t, 
            pre_transform=transform,
            k=args.k,
            khop=args.khop
        )


