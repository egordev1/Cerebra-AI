"""Invertible local-coordinate scene chart; no snapping, placement repair, or forced activation."""
import numpy as np
import scenes as s
GAP=.12; YAW=.20
# (normal axis, side sign, encoded face center) front/right/back/left
FACES=((1,-1,-.75),(0,1,-.25),(1,1,.25),(0,-1,.75))
def enc(x,lo,hi):return (x-lo)*2/(hi-lo)-1
def dec(x,lo,hi):return (x+1)*.5*(hi-lo)+lo
def ratio(x,scale,lo=.01,hi=1.30):return enc(x/scale,lo,hi)
def unratio(n,scale,lo=.01,hi=1.30):return dec(n,lo,hi)*scale
def edge(row,axis,side):return row[axis]+side*row[axis+3]/2
def top(row):return row[2]+row[5]/2
def bottom(row):return row[2]-row[5]/2
def center2(row,parent):return 2*(row[:2]-parent[:2])/parent[3:5]
def uncenter2(q,parent):return parent[:2]+q*parent[3:5]/2



