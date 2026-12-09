Project 3: An Applied Imaging System
In this project you will choose one of three tracks, write a one-page proposal, build it, evaluate it on real data, and package it so someone else can run it. The project duration is merely three weeks and finals week, so this will be an intense period of work. Submit a single PDF containing the report, the statement, and your repository URL.

Track A, computational photography
For this track you will build either a burst or HDR pipeline, or a deblurring pipeline, and evaluate it on captures that you take yourself.

If you build a burst or HDR pipeline, you align the frames, merge them, and tone map the result so that it can be displayed. You already wrote burst alignment for Project 2, so the new work here is the merge and the tone mapping. For HDR you will need bracketed exposures, which means you must vary the shutter time rather than the ISO. Changing the ISO at a fixed shutter time scales the signal and the noise together, so it gives you no additional dynamic range.

Raw values are proportional to light, so the merge is the weighted average described in lecture 14. You are encouraged to verify this on your own camera before you rely on it. Plot the signal against exposure time for a patch of the scene that never clips. The result should be a straight line through the origin. If it is not, your black level is probably wrong. Once you have the radiance map, tone map it both globally and locally and explain which one you would ship. If you would rather not build a radiance map at all, exposure fusion is a reasonable alternative.

If you work with a burst rather than a bracket, the robust merge from lecture 14 is the interesting part. Averaging aligned frames gives you more light without more blur. The robust merge does this while still taking moving objects from the reference frame alone, so they do not smear.

The following are mistakes I made capturing these images myself, and you may be able to avoid them.

Changing the exposure by touching the screen moves the phone, even when it is propped against something solid. I measured rotations of up to about two degrees this way. You should align the frames before you merge them, or use an app that brackets from a single shutter press.
Lock the focus as well as the exposure, and then verify that it worked. In one 26-frame bracket of mine only the first frame was sharp, because a tap intended to set the exposure also set the focus. A smudged lens had done the same thing to an earlier burst. Before you leave the scene, zoom into one frame from each end of the bracket and check.
Keep a capture log that records the device, the app, the settings, the scene and light, what was moving, the frame count, and the file names. One log per experiment is enough, as long as someone else could repeat the capture from it.
If anything in your scene is moving, say so and show it. In a bracket the color channels clip at different exposures, so each channel ends up averaging a different set of moments and the moving part of the scene comes out a color that was never there. The robust merge handles this for a burst, but it does not handle it for a bracket.

Your reference should be a many-frame average taken on a tripod, which is the same construction you used for the demosaicing reference in Project 2, or a chart placed in the scene. Report the residual noise left in whichever reference you use.