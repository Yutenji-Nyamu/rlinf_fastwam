"""Authoritative run lengths for the five-task experiment and the drawer comparison."""
JOINT=200_000
SINGLE=100_000
JOINT_PARTS=30
JOINT_PASSES=2

def length(mode):
    return {'joint':JOINT,'single':SINGLE,'smoke':12}[mode]

def position90(mode):
    return length(mode)*9//10
