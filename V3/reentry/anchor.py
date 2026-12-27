"""Favor the reprojected stationary surroundings when predicted entry competes with the background."""
from functools import partial
from .ground import blend,sample,count,condition
dependencies=['joint.py','ground.py']
readout=partial(blend,strength=.65)
