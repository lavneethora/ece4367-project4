# ECE 4367 Project 4: Playing Card Rank and Suit

Identifies the rank and the suit of a playing card from a photograph,
implemented twice over: once in Python and once in MATLAB.

## Files

    Project4.py         first Python implementation
    Project4_(1).py     full Python implementation
    Project4.m          first MATLAB implementation
    project4_1.m        full MATLAB implementation, matched to the Python one
    card_templates.mat  templates the MATLAB implementation correlates against

## The idea

The card is located against the background and squared up, then the rank and
suit symbols are cut out of the corner and matched against stored templates by
correlation. Connected component filters drop the specks and the fragments that
survive thresholding, and the angle search is subsampled so the sweep stays
quick.

Both implementations were brought to the same output, which is why the two later
files sit alongside the first pair.

## Running it

Python:

    python "Project4_(1).py"

MATLAB:

    run('project4_1.m')

The test images are course material and are not included here. The MATLAB half
reads them from a Test_Images folder.

The Python half needs numpy, pillow, scipy and matplotlib. The MATLAB half is
written against base MATLAB and uses only imread and imshow, so it runs without
the Image Processing Toolbox.
