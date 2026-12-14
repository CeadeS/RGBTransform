import warnings
warnings.filterwarnings('ignore')
import os
import re
import numpy as np
from glob import glob

from tifffile import imread, imwrite, TiffSequence
import argparse
from tqdm import tqdm
import logging
logging.basicConfig(encoding='utf-8', level=logging.CRITICAL)

parser = argparse.ArgumentParser(
                    prog='TIFF per Channel to Multi Channel TIFF converter',
                    description='This program converts single channel TIFF files to multi channel TIFF files',
                    epilog='NutriBee Modul 2')
parser.add_argument('inputpath', default="8bit", help="inputpath to TIFF files")           # positional argument

parser.add_argument('-o', '--outputpath', default = None, help = "outputpath, if not set output will be generated in the current directory")      # option that takes a value
parser.add_argument('-v', '--verbose', action='store_true', help = "more output messages")
parser.add_argument('-r', '--recursive', action='store_true', help = "epen directories inside --inputpath recusively")
parser.add_argument('-n', '--normalize', action='store_true', help = "normalize the image in range uint16")
parser.add_argument('-t', '--transpose', action='store_true', help = "output in broken layout provided cif export script")
args = parser.parse_args()
if args.outputpath == None:
    args.outputpath = os.path.join("./out")

  
tifffiles = [f for f in glob(os.path.join(args.inputpath,'**'), recursive=args.recursive) if re.match(r".*Ch.*(tif$)|(tiff$)|(TIF$)|(TIFF$)", f)]

filepaths, prefixes,channels, suffixes = [], [], [], []
for f in tifffiles:
    filepaths.append(os.path.dirname(os.path.abspath(f)))
    file_name = os.path.basename(f)
    split = file_name.split('_Ch')
    prefixes.append(split[0])
    split = split[1].split('.')
    channels.append(split[0])
    suffixes.append(".".join(split[1:]))

int_channels = sorted([int(c) for c in set(channels)])

n_channels = len(int_channels)
print(f"Images {len(tifffiles)//n_channels} files with {n_channels} channels found. Total tiff files {len(tifffiles)}")
if args.normalize:
    print("Using normalization to to uint16")
if args.transpose:
    print("Transposing with [2,1,0] to match the cif extractor layout")
relevant_prefixes, relevant_suffixes = [prefix for prefix in prefixes[::n_channels]] ,[suffix for suffix in suffixes[::n_channels]]
assert len(filepaths) % len(relevant_suffixes) == 0

minimum, maximum = 65536, 0
with tqdm(total=len(relevant_suffixes)) as pbar:
    for filepath, prefix, suffix in zip(filepaths, relevant_prefixes, relevant_suffixes):
        im = imread([os.path.abspath(os.path.join(f"{filepath}",f"{prefix}_Ch{channel}.{suffix}")) for channel in int_channels])
        minimum = min(im.min(), minimum)
        maximum = max(im.max(), maximum)
        tiffilepath = os.path.join(os.path.abspath(args.outputpath), os.path.relpath(os.path.join(filepath,f"{prefix}.{suffix}"),args.inputpath))
        os.makedirs(os.path.dirname(tiffilepath), exist_ok=1)
        if args.normalize:
            im = (np.stack(im).astype(np.double) / 4095. * 65535.).astype(np.uint16)
        else:
            im = np.stack(im).astype(np.uint16)
        #print(im.shape)
        #break
        if args.transpose:
            im = np.transpose(im, axes=[2, 1, 0])
        imwrite(tiffilepath, data=im, dtype=np.uint16) # .transpose([2,1,0] # for proper channels order
        pbar.set_postfix(min=minimum, max=maximum, file=os.path.basename(tiffilepath), output=tiffilepath)
        pbar.update()