# Viva notes

**One-line summary.** We find potential methane hotspots in Sentinel-5P satellite data with an ensemble of neural
networks, follow them across days, and report how sure we are at every step.

**Where does the data come from?**
The TROPOMI instrument on ESA's Sentinel-5P satellite. It measures sunlight reflected from the ground; methane absorbs
some infrared light, which gives the average methane in the air column (XCH4, in parts per billion).

**What preprocessing did you do?**
1. Keep readings with quality above 0.5.
2. Destripe: each detector row has its own small offset. Removing it cut typical noise from about 10 to 7 ppb.
3. Average onto a 0.1 degree grid.
4. Drop dark or wet ground, where the measurement is unreliable.
5. Subtract the local background, because a leak adds only tens of ppb to about 1,940.

**Why train on simulated plumes?**
There is no complete labelled set of real leaks. We place Gaussian plumes of known strength on real cloud gaps, terrain,
brightness and wind, so we know the correct answer. The weakness is that real plumes are messier.

**Why a U-Net?**
We need a decision for every map cell, and a plume is recognised by its shape. A U-Net sees both fine detail and wider
context. It is small: about 119,000 parameters.

**What are the inputs?** Five maps: methane above background, which cells have data, brightness difference, and wind (east, north).

**How is uncertainty measured?**
- *Per cell:* five networks trained from different starts. Total uncertainty splits into aleatoric (noise in the data)
  and epistemic (the networks disagree).
- *Per hotspot:* confidence is calibrated on separate scenes, so 80% should mean right about 80% of the time.
- *Emission rate:* a 90% range, taken from the errors on calibration scenes.
- *Over time:* a Beta-Binomial model estimates how often a hotspot is active. Cloudy days are not counted as
  "no leak"; they make the range wider.

**How is the emission rate calculated?**
Integrated mass enhancement: rate = wind speed x extra methane mass / plume length, then corrected using simulated scenes.

**How did you avoid cheating in the test?**
Different days: 1-6 March for training, 7-8 for calibration, 9-10 for testing. We also compare with a simple threshold rule.

**How do you know the real hotspots are not random?**
We compared them with 768 plumes over our map that scientists published for 2021 (Schuit et al. 2023). 61% of our
hotspots have one within 40 km, against 19-26% for random points. For hotspots seen on two or more days it is 83%.
We found about half (15 of 31) of the places with repeated 2021 plumes. Both lists use the same satellite, so this is
support, not proof.

**What went wrong, and what did you learn?**
Our first top hotspot was false. It appeared on 7 of 10 days near the Rann of Kutch, but the ground there is dark and wet
(4-8% brightness, about 28% around it), which fools the measurement. High confidence and persistence do not prove a leak,
because a systematic error is persistent too. We added a surface filter and a "Check this one" warning.

**Can you name the company or site that is leaking?**
No. A pixel is about 5.5 x 7 km. We show areas for follow-up with a high-resolution satellite or a ground visit.

**Future work.** More days and seasons, comparison with an independent satellite (for example Carbon Mapper),
ERA5 wind data, and high-resolution follow-up with Sentinel-2.
